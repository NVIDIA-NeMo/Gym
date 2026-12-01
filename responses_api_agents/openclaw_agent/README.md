# OpenClaw Agent

Runs OpenClaw CLI (`openclaw agent --local --json`).
OpenClaw runs its own tools internally.
Resources server is used for verifier.

Minimal, meant to be extended, and currently eval-only. 

## Quick start

OpenClaw is auto-installed on the first local CLI invocation. Starting an agent server for sandbox
sessions does not install or execute OpenClaw on the agent-server host.
Make sure `env.yaml` is also set.

```bash
gym env start \
  --config environments/openclaw_math/config.yaml \
  --model-type openai_model

gym eval run --no-serve --agent openclaw_math_agent \
  --input environments/openclaw_math/data/example.jsonl \
  --output openclaw_rollout.jsonl --limit 3
```

## Model configuration

The default config binds `model_server` to Gym's `policy_model` and uses
`${policy_model_name}`. The adapter generates the OpenClaw provider configuration
for both local CLI calls and sandbox sessions. Configure the endpoint and API key
on the Gym model server.

Existing local callers may still supply their own OpenClaw provider configuration
when `model_server` is unset.

Compared with the previous shipped YAML, the fixed `nvinf` provider/model block
is removed. `workspace_root`, `openclaw_agent_id`, `thinking`, `system_prompt`,
`extra_args`, `env`, and `concurrency` now use class defaults unless overridden.
`resources_server` is now `null`: local `/run` needs an explicit Resources binding.
Session install/close timeouts default to 600/60 seconds.

## Config fields

- `concurrency`: max simultaneous `run()` calls
- `command`: the OpenClaw command, split on spaces so a multi-word launcher works (e.g. `npx openclaw`)
- `model`: `<provider>/<model-name>` (see Model id)
- `model_server`: optional Gym model server used to generate the provider entry
- `context_window`: context limit for a generated model entry. Set it to the model server's maximum
  context length (`max_model_len` for vLLM). OpenClaw uses it to lower a call's requested output when
  the input is long, to decide when to compact (summarize) the conversation, and to cap long tool
  results, so changing it can change rollouts. When unset, OpenClaw 2026.6.11 assumes 200,000 tokens,
  and on a server with a smaller limit, long episodes can send requests the server rejects. Gym's
  `vllm_model` turns each rejection into an empty reply by default; OpenClaw does not see that as a
  context overflow, so it does not compact, and the run ends early.
- `max_output_tokens`: most output tokens OpenClaw requests per call for a generated model entry; it
  requests less when its estimate of the input leaves less room in `context_window`. When unset,
  OpenClaw 2026.6.11 uses 8,192.
- `workspace_root`: where per-request workspaces are created and deleted
- `openclaw_agent_id`: passed to `--agent`
- `thinking`: passed to `--thinking` (off, low, medium, high, ...)
- `system_prompt`: prepended to the user message
- `setup_timeout`: seconds for `openclaw setup`
- `timeout`: seconds for the `openclaw agent` run
- `model_timeout_seconds`: request and stream-idle timeout for the generated Gym model provider
  (default: 600 seconds). OpenClaw still caps this by the overall agent deadline. Explicit provider
  `timeoutSeconds` settings in local-mode `openclaw_config` take precedence.
- `extra_args`: extra flags appended to `openclaw agent`
- `env`: extra env vars for the subprocess (e.g. provider API keys)
- `openclaw_config`: deep-merged into the generated `openclaw.json`
- `openclaw_version`: exact version to pin on install (npm ranges such as `^2026.9.0`
  are rejected); overridden by the `OPENCLAW_VERSION` env var, and falls back to
  `setup_openclaw.DEFAULT_OPENCLAW_VERSION`. An already-installed `openclaw` is only
  reused when `openclaw --version` reports exactly the resolved version; anything else
  is reinstalled on first local use after a restart. After an install, the launcher
  selected on `PATH` must report the requested version, or that local request fails.
  Note: releases ≥ 2026.9.0 store session history in SQLite instead of JSONL, which
  the agent's transcript reader does not support yet — tool results and interrupted
  sessions are not captured, so stick to 2026.6.11 until that lands.
- `node_bin_dir`: directory put before `PATH` when running `openclaw`. Setup uses the
  same order for its version probes and for `npm`, so a bundled runtime is checked
  as the rollout will use it.
- `OPENCLAW_NODE_VERSION` (env only): Node.js version fetched when `npm` is absent
  (default `24.21.0`, the newest release of the Node 24 LTS line OpenClaw supports).
  The build is picked for the host platform — Linux, macOS and Windows on x64 and
  arm64. Other platforms raise, since nodejs.org publishes no build for them;
  install Node.js yourself and put `npm` on `PATH`.

Runtime compatibility is validated before reuse: a system `npm` is only used when
its `node` satisfies the `engines.node` range of the requested OpenClaw release
(`setup_openclaw.OPENCLAW_ENGINES_NODE` for pinned releases, `npm view` for
others), and a cached local toolchain is only
reused when it reports exactly the requested Node version. Incompatible runtimes
are replaced, not bypassed silently.

The host installer settings above apply only to local CLI calls, with installation deferred
until the first call rather than startup. Concurrent callers share one background-thread
attempt; it does not block the event loop, and failed installs can be retried.
Sandbox sessions use their separate in-sandbox installer and the exact
configured `openclaw_version`; host environment overrides do not change that runtime.

`configs/openclaw_agent.yaml` supports both paths: an agent session selects sandbox
execution; no agent session selects the local CLI. Invalid or closed sessions are
rejected, never retried on the host.
Local `/run` requires a Resources binding; direct `/v1/responses` does not.


## EnvironmentServer sandbox sessions

The sandbox path runs OpenClaw and its file/process tools inside the task sandbox created by
Resources. The agent server borrows `SandboxAccess`, installs the pinned runtime, launches one
invocation in `SandboxAccess.workdir`, and disconnects after confirmed cleanup. Resources retains
ownership of task preparation, verification, and sandbox destruction.

Load the independent benchmark, harness, and generic EnvironmentServer definitions. For example,
with an already prepared SWE-Pro JSONL and a reachable policy model, create a run config:

```yaml
config_paths:
  - resources_servers/swebench_pro/configs/swebench_pro.yaml
  - responses_api_agents/openclaw_agent/configs/openclaw_agent.yaml
  - environment_servers/single_agent_turn_legacy/configs/single_agent_turn_legacy.yaml

# Route existing prepared flat rows through sandbox session orchestration.
environment_routing_mode: legacy
environment_server_name: single_agent_turn_legacy

single_agent_turn_legacy:
  environment_servers:
    single_agent_turn_legacy:
      resources_server: {type: resources_servers, name: swebench_pro_resources_server}
      agent_server: {type: responses_api_agents, name: openclaw_agent}
```

Save it as `run.yaml`, then run:

```bash
gym env start --config run.yaml --model-type openai_model

NEMO_GYM_ALLOW_UNSUPPORTED_PAIRING=1 \
  gym eval run --no-serve --config run.yaml --model-type openai_model \
  --agent openclaw_agent \
  --input /path/to/prepared-swe-pro.jsonl --output outputs/openclaw-rollout.jsonl --limit 1
```

Supply the sandbox provider config through `env.yaml` or an additional `--config` file, and ensure
`policy_model_name`, `policy_base_url`, and `policy_api_key` match the reachable model endpoint.
Prepared rows keep benchmark task data and prompts; `task_source`, when present, must name the
selected Resources server. `--agent` selects the harness for existing rows. No extra standalone
materialization script is required.

SWE-Pro currently has a legacy `allowed_agents` list that excludes OpenClaw. The explicit
`NEMO_GYM_ALLOW_UNSUPPORTED_PAIRING=1` opt-in permits this smoke without replacing benchmark or
verifier settings. Use the environment form with `--no-serve`: the current collector reloads its
server config from the head server and can lose the CLI-only `--allow-unsupported-pairing` flag. It does not establish compatibility with other benchmarks. Switch compatible components
by changing their independent config paths and the two EnvironmentServer references; keep
benchmark data, preparation, and verifier settings with Resources. There is no combined
benchmark/harness preset.

Submit episodes to **EnvironmentServer `/run`**. It seeds Resources, opens the agent session,
calls the rollout-scoped Responses endpoint, closes the agent, verifies, and closes Resources.
The model server address must be reachable from inside the task sandbox. Its `/ng-rollout/.../v1`
route is embedded in OpenClaw's Chat Completions provider configuration to retain model-call linkage.

The sandbox adapter sets OpenClaw's provider `timeoutSeconds` to `model_timeout_seconds` (600 seconds
by default). This raises the upstream 120-second idle watchdog so buffered reasoning responses can
finish. For example, set `openclaw_agent.responses_api_agents.openclaw_agent.model_timeout_seconds`
to `1200` for a 20-minute model-call limit. Increase the separate `timeout` and EnvironmentServer episode
deadline when a task needs more total time; increasing those alone does not raise the model-idle limit.

The installer supports Linux glibc on x86_64/aarch64 and musl on x86_64. The task image needs no Python:
the supervisor and harness runner are Bash scripts. Session setup installs a missing Bash with apt-get or apk
when running as root; otherwise preinstall Bash. Existing tools are preserved. Node 22.19.0 and OpenClaw are installed under
`/tmp/nemo-gym-openclaw-node-22.19.0-<version>`. Node archives are checked against upstream SHA-256
sums; the installed package version is verified before caching and when reusing a cached runtime.
A version-scoped `flock` serializes runtime installation and cache validation across session setup
attempts. Missing `flock`, `curl`, CA certificates, `tar`, `gzip`, `sha256sum`, and `awk` are installed with `apt-get` or `apk` only when
running as root. Other images receive an actionable prerequisite error. Installation errors include
the failed command, exit status, provider error, stdout, and stderr. Supporting these architectures does not establish
validation on every task image; record the actual image digest and runtime versions with each run.

The runner uses ordinary sandbox `exec`; no PTY/session API is required. Its internal deadline
leaves time for harness termination before the provider deadline. Session close requests a stop and
waits for a cleanup receipt before detaching. A disconnected HTTP waiter leaves the shared invocation running. A missing or failed receipt blocks verification.
For old musl images, a checksum-pinned C++ runtime is extracted privately and used only by the
private Node binary; task Node/Python and the global library search path are not replaced.

Per-session OpenClaw state/config, prompt, transcript, and supervisor output are isolated under
`/tmp/nemo-gym-openclaw-sessions/`. OpenClaw reads the generated config directly without onboarding
or creating bootstrap files in the task repository. Task HOME, XDG directories, PATH and
dependencies are preserved for tools and verification.
The sandbox adapter enables `read`, `write`, `edit`, `exec`, and `process`; subagent/channel and user-plugin
execution and required direct-HTTP tool grants are unsupported. MCP tool grants become streamable-HTTP
`mcp.servers` entries, and the model sees their tools as `<grant>__<tool>`; `mcp_tool_timeout_seconds` sets
their per-request timeout. Before the agent runs, the adapter connects to each grant with
`openclaw mcp probe <grant> --json`: a required grant that does not connect fails the activation, and an optional
one is left out and reported as an `mcp_server_skipped` gap. The pinned `probe --json` exits 0 when a connection
fails, so a grant counts as connected only when the JSON lists it under `servers` with no diagnostic for it.
Each probe runs under the same process supervisor as the agent, with its own directory and cleanup receipt, so a
probe that exceeds its 120-second limit is stopped inside the sandbox (some providers stop only their local client on
an exec timeout). The agent starts only after the probe's termination is confirmed, and session close stops a probe
that is still running before it releases the sandbox. A grant can pass the probe and still fail when the agent
starts; OpenClaw then logs `failed to start server "<grant>"` and runs on without its tools. The adapter reads that
from the run's stderr: a required grant fails the activation with HTTP 502, and an optional one is reported as an
`mcp_server_skipped` gap. A probe failure in a 502 or a gap names only the error kind, an HTTP status, a bootstrap
class (such as a missing executable) and the configured server's URL origin; the probe's own output, which can
echo server responses, stays in its files in the session directory. OpenClaw's internal `gateway`
exec host refers to the embedded CLI process inside the borrowed sandbox.

In sandbox sessions, a bundled `nemo-gym` provider plugin preserves tool-call IDs and reasoning
when replaying Gym model responses and keeps OpenClaw's openai-completions turn repairs; the
local `/run` path does not load it. OpenClaw's generic custom-provider policy otherwise strips
punctuation from IDs, breaking tool-result identity. The adapter requires the plugin's per-session
readiness receipt before accepting a response. This detects a missing hook after execution;
it does not prevent earlier model or tool calls. Missing readiness retains transcript evidence
and fails activation before verification with a typed harness failure (`agent_route_failed`, operation
`openclaw.replay_policy`); like any agent 5xx, the Environment Server reruns the episode under its attempt
cap without grading it. The failure reason keeps the worker's own error,
such as a startup crash. A supervisor timeout before any model/tool activity
remains an incomplete response eligible for verification, even if startup ended before the
receipt was written; the missing receipt is still recorded as an observation gap.

The plugin also exposes an executable bare-name alias for each uniquely named, provider-safe tool in
the session's granted MCP catalog. For example, `bash_command` and the original
`browsecomp_advanced_harness_re__bash_command` call the same tool. OpenClaw can replay the exact
name the model emitted. A name shared by multiple tools or already used by a native tool remains
available through its qualified MCP names.

Sandbox request support is deliberately explicit:

- One activation per session. Concurrent sessions are independent.
  Identical activation requests join the running task or replay its result/error. A different request
  is rejected with HTTP 409. Session close owns cancellation; waiter cancellation does not stop the harness.
- EnvironmentServer assigns the session ID. Repeating the full seed request is idempotent, even
  without the original cookie; reusing its ID for different inputs is rejected. Close accepts the
  explicit ID and episode without a cookie, including after a lost seed response. Closing an
  unknown ID prevents a delayed seed from creating it. Filesystem paths use independent random IDs.
- A text user prompt, optionally preceded by one system message. Text-part arrays are accepted.
  Configured `system_prompt`, request `instructions`, and the optional system message are joined
  and prepended to OpenClaw's user prompt. The harness retains its own system prompt.
- The request `model`, when supplied, must match the configured model.
- `max_output_tokens`, `temperature`, `top_p`, reasoning overrides, tool-selection controls, output
  schemas, history replay, request `metadata`, and other unsupported Responses options are rejected before activation.
  This includes `metadata.extra_body.seed` added by `num_repeats_add_seed`; disable that option
  for sandbox sessions. Request `metadata.chat_template_kwargs` is also rejected; configure it
  on the Gym model server instead.
  To limit output, set the agent config field `max_output_tokens` instead. It is written as
  `maxTokens` of the generated model entry, so it is the most output OpenClaw requests per call. Set
  `context_window` as well (see [Config fields](#config-fields)); a `max_output_tokens` that is not
  positive or exceeds `context_window` is rejected. Model metadata does not prove an effective
  inference limit: verify it against the captured requests on the Gym model server. An episode-wide
  token budget is not implemented.
- Custom command, environment, OpenClaw config, Node path, extra arguments, and agent-ID overrides
  are rejected for sandbox sessions. Existing callers without an agent-session cookie retain the
  local CLI behavior and configuration. Both paths now include request `instructions` in the
  same configured-system, request-instructions, input-system order.

Successful and limit-truncated Responses retain reasoning, tool calls/results, and final or partial text.
Sandbox sessions forward their invocation ID as `x-session-id`, separately from the rollout URL,
so capture can attach rejected model attempts without a response ID to the correct invocation.

A terminal assistant model error returns a failed response with its original message, partial
output, usage, and `ng_agent_outcome`. HTTP errors retain their upstream status as
`model_request_error`; unrecognized causes remain `unknown`. The environment decides whether
to verify, retry, or fail using its outcome policy. Runtime, cancellation, and cleanup failures
still raise errors, with transcript evidence retained by close.
A CLI precheck or provider refusal reported as `context_overflow` returns a failed response with
`model_context_limit`, its original message, partial output and usage. The Environment Server defaults
to failing this outcome. Set `agent_outcome_policy.by_failure_kind.model_context_limit` to `verify`
to grade the partial work or `retry` to run the episode again. Cleanup failures still fail the activation.
Usage sums observed assistant model calls, including cache reads/writes and failed final calls.
Transcript rewrites retaining the same response ID and message count once; synthetic CLI summary
messages carrying cumulative usage do not count again or override the model's terminal status.
Conflicting messages with the same response ID are excluded with an accounting gap. Records without
response IDs count separately with an identity gap, since their duplication cannot be established.
Auxiliary model calls, such as compaction, are absent from the transcript. A coverage gap is always
reported because interrupted compaction need not leave an event. Totals therefore need not equal
all backend calls. Missing per-call usage and
unavailable reasoning-token details are also reported as observation gaps; the full branch history is retained.
An explicit wall or model-output limit returns partial output as `incomplete`.
Do not infer rollout success from reward alone. Close returns the captured observations,
including salvaged transcript evidence after cancellation.

The supervisor stops live harness-group processes. On timeout or close it also kills, within
the cleanup deadline, the harness's descendants in other process groups (typically tools in
their own sessions) and processes that inherited the harness's `NEMO_GYM_SUPERVISOR`
environment marker, such as services a tool daemonizes during the stop. Processes that left
the harness before the stop, typically services from completed tools, remain for the sandbox
owner to stop later.
Natural CLI exit cannot distinguish unfinished tools in other sessions from services;
those processes may still change task files. The stop-time cutoff also has PID races and
cannot classify later service forks. It is not a security boundary.
The sandbox launcher sets `OPENCLAW_NO_RESPAWN=1` to keep the CLI in the supervised group.
The supervisor and the runner above OpenClaw are bash scripts, so a task agent's
`pkill -f python3`, `pkill python3` or `killall python3` does not end OpenClaw.
Services must use task-owned files rather than the temporary agent session directory. Close is serialized and checks the receipt, process handle,
adapter-owned file removal, and disconnect before succeeding. Unknown launch outcomes and missing
or negative termination evidence block verification. Missing evidence remains retryable;
a final negative receipt permits borrowed connection release while the activation stays failed.
A successful close fences the session, and a retried close gets the saved reply,
for `session_close_retry_window_seconds` after cleanup (300 seconds by default); traffic
and retries do not shorten or extend the window. Stale cookies continue to reject activations after
the fence expires and never enter the host CLI path.

The shared `SimpleResponsesAPIAgent` lifecycle owns session identity, locks, and fences. `session_lifetime_seconds` has been removed: the episode owner and provider TTL govern
abandoned-session recovery; there is no adapter timer cancelling active sessions. Setup failures
whose cleanup fails retain cleanup-only state through `AgentSessionSetupError`.
`timeout`, `model_timeout_seconds`, `sandbox_install_timeout_seconds`, and `session_close_timeout_seconds` must be positive
and finite. The shared `session_close_retry_window_seconds` bounds fences and saved replies.

Session state lives in the worker that seeded the session.
With several agent workers, session routing sends each session's requests to the worker that seeded it.
Missing evidence or failed release
retains the session for retry. Releasing a final failed activation does not make it gradable.
Cached runtime files and preserved task services remain until Resources destroys the sandbox.

This path is eval-only. Working inference does not establish training token-ID/logprob support.
A tool-and-verifier smoke is required for the actual image/model configuration before review;
unit tests alone do not establish runtime compatibility or benchmark accuracy. Process/memory/setup
and close-latency overhead have not been benchmarked at scale.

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
`sandbox_runtime_dir` to an absolute sandbox path that holds `node/` and `openclaw/` as the installer lays them out.
Build it into the image with `bash install_openclaw_runtime.sh <dir> <openclaw_version>`; the image also needs `bash`,
since the session prepare step would otherwise run `apk` or `apt-get`, which the policy blocks. Instead of installing,
setup checks that the runtime's Node is 22.19.0 or newer, that the CLI runs, and that the package declares
`openclaw_version` (an exact match), and refuses the seed with a 422 when any of these fails.

Under `model_only`, a required MCP grant is refused at seed with a 422, since the policy would block its host; under
`model_and_tools`, a grant at an address the sandbox cannot reach, such as loopback, refuses the seed. Under
`model_only` an optional grant is still written to OpenClaw's configuration and its probe can wait up to 120 seconds
before it is dropped. The policy is only as strong as the OpenSandbox server's egress mode: in `dns` mode only name
resolution is filtered, so a hard-coded IP bypasses it; `dns+nft` also enforces it at the IP layer and is needed for
full isolation. A borrowed sandbox relies on its owner's network policy.

`configs/profiles/benchmark.yaml` is a swappable profile for benchmarks whose Resources server supplies no sandbox,
such as HLE. It leaves `resources_server.name` unset (`???`), so Gym composes this agent onto the benchmark's own
agent instance, and each session creates its own sandbox through the `sandbox` provider. That sandbox must reach the
model server by address, so the profile sets `use_absolute_ip: true` and keeps the head server and the agent itself
on `127.0.0.1`: the head server's config endpoint is unauthenticated, and an unseeded request to the agent runs the
harness on the Gym host. The profile sets the sandbox's lifetime (`ttl_s`), which OpenSandbox otherwise ends after
10 minutes. Supply the image in `sandbox_config.image`; set other `sandbox_config` keys under the profile's own
instance name, `openclaw_agent.responses_api_agents.openclaw_agent.sandbox_config`.
It sets `network_access: model_only`, so the sandbox reaches only the model server; a search preset
overrides it with `model_and_tools`. A restricted sandbox cannot download OpenClaw, so supply
`sandbox_runtime_dir`.

HLE, HLE Diamond, GPQA and APEX Shortlist need no Environment Server setting: their judges serve no tools, so their
Environment Servers grant the agent none. This agent rejects a required `direct_http` grant with a 422, so a
benchmark whose Resources server serves its tools over direct HTTP does not pair with it.

## Conformance checks

Run adapter tests in their own environment, including compatibility `/run`, concurrent signed-cookie
isolation, borrowed-sandbox ownership, timeout/cancellation cleanup, close replay, and rollout/token
capture routing:

```bash
gym env test +entrypoint=responses_api_agents/openclaw_agent +should_validate_data=true
```

On Linux, run the real pinned CLI against all eight scripted model/tool/error scenarios:

```bash
python -m scripts.harness_conformance.ci install --harness openclaw
python scripts/run_harness_conformance.py --harness openclaw --output results/openclaw-conformance
```

Use a fresh output directory. Session setup installs OpenClaw 2026.6.11 and Node 22.19.0 in
its local sandbox; no model credentials or host OpenClaw installation are required.
The registry also selects OpenClaw in the shared conformance CI matrix.
See the [runner guide](../../scripts/harness_conformance/README.md) for reports and rerun flags.
These probes use an agent-owned local sandbox and retained-output verification; borrowed sandbox
and real process cleanup are covered separately by the adapter tests. To enable the optional
real CLI termination test after the probe installer has run:

```bash
export GYM_TEST_OPENCLAW_ENTRYPOINT=/tmp/nemo-gym-openclaw-node-22.19.0-2026.6.11/openclaw/node_modules/openclaw/openclaw.mjs
export GYM_TEST_OPENCLAW_NODE=/tmp/nemo-gym-openclaw-node-22.19.0-2026.6.11/node/bin/node
gym env test +entrypoint=responses_api_agents/openclaw_agent +should_validate_data=true
```

A passing token-capture routing test proves the generated URL includes the capture route;
it does not establish training token-ID/logprob fidelity. Validate each real model/sandbox
pairing separately and inspect its agent response, verifier result, health, and cleanup evidence.
