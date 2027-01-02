# OpenCode Agent

`configs/opencode_agent.yaml` uses a Gym model server and supports sandbox
EnvironmentServer sessions and local CLI calls. An agent session selects the
sandbox; without one, requests run locally. Invalid or closed sessions fail.
Episodes use an Environment Server; the default agent `/run` returns HTTP 422.
Direct local `/v1/responses` remains available without a Resources binding.

The agent runs OpenCode 1.19.6 by default. `opencode_version: "2.3.2"` selects OpenCode 2 through the same
adapter; see [OpenCode 2](#opencode-2) for what differs.
Sandbox sessions also accept a [full commit SHA](../../fern/versions/latest/pages/evaluation/harness.mdx#test-a-commit-before-release) in `opencode_version`
and an optional GitHub fork URL in `opencode_repo`. Use Linux x86_64 with glibc and `sha256sum` and leave
`sandbox_executable_path` and `sandbox_executable_sha256` unset.

The default was 1.17.11 before. A config without `opencode_version` now runs 1.19.6, so its scores are not comparable
with earlier runs. A config that supplies OpenCode, or files built for one release of it, sets `opencode_version` to
that release: an executable (`sandbox_executable_path`), an image with the runtime installed, or plugin dependencies
(`sandbox_plugin_dependencies_path`). Setup refuses an executable that reports another version. The repository's
configs that ship OpenCode 1.17.11 pin it, and so do the recipes whose results were recorded on it (Partner IF's SWE
tasks, DeepSWE, the Agentic-VBench training entry, the Nemotron 3.5 Super recipes). A local call uses the `opencode` on
the host's PATH when there is one and fails unless it reports the configured version: upgrade it
(`npm install -g opencode-ai@1.19.6`) or pin the version it has. The deprecated `opencode_sandboxed_agent` shares this
default, and its configs (`configs/opencode_sandboxed_agent.yaml` and the presets built on it) pin 1.17.11.

What 1.19.6 does differently from 1.17.11, and a recipe may notice: it retries a failed model call at most 5 times
(about a minute without `Retry-After`) where 1.17.11 retried until the activation timeout, so a longer endpoint outage
fails the run (see [Deprecated local episodes](#deprecated-local-episodes) for local runs); it no longer sends its own
temperature and `top_p` for Qwen model IDs; compaction keeps up to 15k recent tokens, and its summary has other
sections (`vllm_model`'s `compaction_summary_sections` lists 1.17.11's); it replaces the oldest images once a request
carries more than 25 MiB of them (see [EnvironmentServer sessions](#environmentserver-sessions)); and a provider call that sends no headers
or no stream data for 300 s fails, which Gym's model server prevents with keepalives but a provider the config defines
itself does not.

Training token-ID capture is off by default. Enable the agent's `token_id_capture`
only when explicitly collecting training data; evaluation observability remains independent.

The main config loads `configs/permissions/default.yaml` through `config_paths`.
It preserves the existing command restrictions; run configs can override individual
permissions under `opencode_agent.responses_api_agents.opencode_agent.opencode_config.permission`.
These command filters are not network or filesystem isolation.
They are adapted from Gym's benchmark runner restrictions, not OpenCode defaults,
and apply to local calls too. The profile also denies the `webfetch`, `websearch` and
`skill` tools. Subagents (`task`) are intentionally enabled for this
general-purpose integration; the separate `opencode_sandboxed_agent` benchmark
profile still disables them. Use explicit `permission` overrides when comparing scores.
The command filters were written for SWE-style repositories: they also deny Git history
commands (`git reflog`, `git show`, `git log --all`, ...) and every `git fetch`, which some
terminal tasks need (for example recovering a lost commit or fetching a local bundle).
Allow those per run with `permission.bash` rules when a benchmark requires them.
Restrict tools with `permission` rules, not a `tools` map: OpenCode 1.17.11 and 1.19.6 place the keys
a `tools` map names before the permission map's `"*"` rule and applies the last matching rule,
so `"*": allow` then overrides every rule for those keys (naming `bash` voids every command filter).

Other flat-row benchmarks keep the `opencode_sandboxed_agent` entrypoint and configuration for their
Resources-owned lifecycle. HLE and APEX Shortlist run this agent from their plain-named OpenCode presets, with
`configs/profiles/offline_science.yaml`; their `*_legacy_agent` presets keep the deprecated agent.
BrowseComp's `benchmarks/browsecomp/configs/browsecomp_opencode.yaml` runs this agent in the sandbox that
`opencode_search` lends, with owner-staged plugins, `compaction.reserved` and `exclude_compaction_summaries`. The
other BrowseComp OpenCode preset, `browsecomp_opencode_legacy_agent.yaml`, keeps the deprecated agent; the
BrowseComp README lists how the two differ.

The old `opencode_sandboxed_agent` package remains separate; only its shell PATH
quoting is fixed for directories containing spaces.

## Deprecated local episodes

Existing callers of the agent's local `/run` can select
`configs/opencode_legacy_agent.yaml` in place of `configs/opencode_agent.yaml`.
It keeps the `opencode_agent` instance name and selects `legacy_app.py`.
For a custom instance that sets its own entry point, set
`responses_api_agents.opencode_agent.entrypoint: legacy_app.py` on that instance.
Keep its Resources binding and `legacy_agent` Environment Server routing.

This entry point preserves local seed → responses → verify orchestration,
including cookies, rollout identity, observations and trajectory metadata.
It requires `resources_server` and refuses sandbox-session `/run` calls.
New configurations should use the default `app.py` and agent sessions below.

A local run that OpenCode ends with a nonzero exit is reported as a sandbox session reports it. The response is
`failed`, with the endpoint's HTTP status when OpenCode recorded one; a context overflow leaves it `incomplete`,
with the cause `model_context_limit`.
This entry point verifies only the responses the agent outcome policy grades: an endpoint outage or an unexplained
exit fails the rollout with HTTP 502 and no reward instead of scoring 0, while a rejected request (400, 413, 422)
and a context overflow are graded.
The SWE `*_legacy_agent` recipes use the separate `opencode_sandboxed_agent`
package and do not need this local compatibility entry point.

## EnvironmentServer sessions

Compose this agent with a Resources server that supplies `SandboxAccess` and the
generic EnvironmentServer. For example, an already prepared SWE-Pro JSONL can use:

```yaml
config_paths:
  - resources_servers/swebench_pro/configs/swebench_pro.yaml
  - responses_api_agents/opencode_agent/configs/opencode_agent.yaml
  - environment_servers/single_agent_turn_legacy/configs/single_agent_turn_legacy.yaml

environment_routing_mode: legacy
environment_server_name: single_agent_turn_legacy

single_agent_turn_legacy:
  environment_servers:
    single_agent_turn_legacy:
      resources_server: {type: resources_servers, name: swebench_pro_resources_server}
      agent_server: {type: responses_api_agents, name: opencode_agent}
```

Save as `run.yaml`, supply the model and sandbox provider settings in `env.yaml`,
and use a model endpoint reachable from inside the sandbox:

```bash
gym env start --config run.yaml --model-type openai_model

NEMO_GYM_ALLOW_UNSUPPORTED_PAIRING=1 \
  gym eval run --no-serve --config run.yaml --model-type openai_model \
  --agent opencode_agent --input /path/to/prepared-swe-pro.jsonl \
  --output outputs/opencode-rollout.jsonl --limit 1
```

The explicit opt-in is needed because SWE-Pro retains its existing `allowed_agents`
list. It does not change benchmark defaults or establish accuracy. Prepared rows
must contain the full prompt, including requirements and interface; `task_source`,
when present, must identify the selected Resources server. This bridge accepts
existing flat rows but orchestrates agent sessions; it does not call agent `/run`.
No additional benchmark preset or taskset materialization is required.

EnvironmentServer seeds Resources, opens the agent session, calls the rollout-scoped
`/v1/responses`, closes the agent, verifies, and closes Resources. The supplied
sandbox is borrowed: the agent disconnects, while Resources owns destruction.
Without access, configure `sandbox_provider` and `sandbox_config` on the agent to
create an agent-owned sandbox; it is destroyed on close. Verifiers that inspect
task files must use a Resources-owned sandbox. Missing access and provider is an
error, never a fallback to local execution.

An EnvironmentServer can stop a run in flight with `POST /rollouts/{rollout_id}/stop`,
as `single_agent_turn` does with `end_on_task_state` once the episode's task has ended.
The supervisor ends OpenCode as at its time limit, and the reply is built from what
OpenCode saved, as for a timeout, with `metadata.ng_rollout_stop` recording the stop;
a stop that says the task has ended (`"completed": true`) answers `status: completed`.
As at the time limit, a step the stop cut short (at a task's end, the step whose tool
call ended it) has no stored usage, so the reply has none (see `model_call_usage_unavailable`
below). A stop before OpenCode saved anything, or before its launch, answers with no output;
a saved conversation that cannot be copied out of the sandbox fails the capture instead.
With [partial-rollout checkpoints](#partial-rollout-checkpoints), a launch that a
checkpoint stopped is not relaunched after a rollout stop: its output is the reply. That
holds for a stop that arrives once the launch has ended, while the checkpoint holds the
activation or while the relaunch is prepared or stages its files; such a stop answers
`"stopped": true`.

`network_access: model_only` limits an agent-owned sandbox's egress to the model
server's host; `model_and_tools` also allows the host of each MCP grant. Each
allowed host is open on every port. The OpenSandbox policy is set when the sandbox
is created, so a session that borrows a task sandbox rejects any value other than
`inherit` (the default, the provider's network), and it cannot be combined with
`sandbox_config.provider_options.network_policy`. Such a sandbox cannot download
the runtime: set `sandbox_executable_path` and `sandbox_executable_sha256`, or use an
image that already holds the runtime at `/tmp/nemo-gym-opencode-runtime-<opencode_version>`
(see [Offline sandbox runtimes](#offline-sandbox-runtimes-and-native-model-identity)).
Without either, the seed is accepted and each attempt then fails downloading OpenCode.
Preinstall or pin `rg` too: without one, setup fails (see below).
Under `model_only`, a required MCP grant is refused at seed with a 422, since the
policy would block its host; under `model_and_tools`, a grant at an address the
sandbox cannot reach, such as loopback, refuses the seed. A borrowed sandbox relies on
its owner's network policy. The policy is only as strong as the OpenSandbox server's
egress mode: in `dns` mode only name resolution is filtered, so a hard-coded IP
bypasses it; `dns+nft` also enforces it at the IP layer and is needed for full isolation.

Session setup installs the pinned OpenCode runtime inside the sandbox. The image
needs Linux and Bash; it does not need Python. Missing Bash can be installed with
apt-get or apk when running as root; otherwise preinstall it.
Online installation needs GitHub access, curl, tar, gzip and a Debian or RHEL CA
bundle, and `sha256sum` for a release whose digests are pinned (`OPENCODE_RELEASE_SHA256` in `runtime.py`: 1.17.11,
1.19.6, 2.2.7 and 2.3.2), which setup does not install. Missing required packages are installed with apt-get or apk as root;
non-root images must preinstall them. OpenCode's grep and glob tools need `rg`, and
would otherwise fail inside the trajectory with no failure recorded. Setup runs
`rg --version` on the task `PATH` and keeps a working `rg`. Without one, the agent
server downloads ripgrep 15.1.0 on its own host (`x86_64` and `aarch64`), checks the
release archive against its pinned SHA-256, caches it under
`~/.cache/nemo_gym/opencode/ripgrep`, and uploads the executable, which is then staged
like a pinned rg (see [Owner extensions](#owner-extensions)); a sandbox without network
still gets one (`sandbox_ripgrep_upload`, on by default). With the upload off, setup tries
apt-get or apk as root and fails if `rg` is still missing, unless
`sandbox_ripgrep_download: true` lets OpenCode download ripgrep on demand, which
needs GitHub access from the sandbox. Cached matching OpenCode runtimes need no
runtime download. A pinned binary is never downloaded. Task dependencies are preserved.

Local and sandbox execution share `runtime.OPENCODE_VERSION` and the model-call
correlation plugin. The plugin is uploaded into each sandbox when model-call
observability is enabled. Sessions disable automatic updates and models.dev fetches.

The runner uses ordinary sandbox `exec`, with an internal deadline.
The supervisor stops live harness-group processes. On timeout or close it also kills, within
the cleanup deadline, the harness's descendants in other process groups (typically tools in
their own sessions) and processes that inherited the harness's `NEMO_GYM_SUPERVISOR`
environment marker, such as services a tool daemonizes during the stop. Processes that left
the harness before the stop, typically services from completed tools, remain for the sandbox
owner to stop later.
Natural CLI exit cannot distinguish unfinished tools in other sessions from services;
those processes may still change task files. The stop-time cutoff also has PID races and
cannot classify later service forks. It is not a security boundary.
The supervisor and the runner above OpenCode are bash scripts, so a task agent's
`pkill -f python3`, `pkill python3` or `killall python3` does not end OpenCode.
The supervisor counts a SIGTERM, SIGINT or SIGHUP as a stop only once `stop.request` exists.
It ignores such a signal that arrives earlier and counts it in its cleanup receipt.
The agent server reports the count in a `harness_signals_ignored` observation gap.
If a harness process dies anyway and nobody stopped it, the error of the failed run and its
observation gaps say `harness_killed`: the supervisor left no receipt and the launch shell ended
by a signal or its status is unknown, or the runner exited with 128+N, N up to 64 (it or OpenCode
ended by signal N; 137 is also an OOM kill).
The label is `agent_killed_harness` only with positive evidence that tools signalled the
supervisor: at some point in the turn, the supervisor ignored a stop signal. It does not say that such
a signal ended OpenCode: another kill, such as an OOM kill (137), may have done that.
The CLI must exit before
its SQLite database is copied to the agent server and exported there; services must use task-owned files rather than the
agent session directory, which close removes. Capture requires confirmed termination.
Missing evidence remains retryable; a final negative receipt skips capture and verification
but permits connection release. A successful close fences the session and keeps its saved reply for `session_close_retry_window_seconds` (default 300).
Session state lives in the worker that seeded the session.
With several agent workers, session routing sends each session's requests to the worker that seeded it.
Provider TTL and the episode owner handle abandoned sessions. Process cleanup is not a hostile-code security boundary.

Tool shells retain the task HOME and XDG directories through the shell environment hook,
so home-directory deliverables survive agent close. The CLI keeps private HOME and XDG
directories for configuration and SQLite state, including its separate `~/.opencode` lookup.
Use absolute paths for OpenCode file tools and shell `workdir`; CLI-side tilde resolution uses
its private HOME. The adapter requires a fresh successful-initialization receipt from
the task environment hook before accepting a gradable result. A missing or invalid
receipt fails the activation even if the CLI ignored a plugin-loading error.
`SandboxAccess.env` is forwarded over the sandbox's values, except `PWD`, which stays the
task workdir. A seed is rejected with HTTP 422, before the agent connects to the sandbox,
when an entry's name begins with `OPENCODE_`, `OPENAI_` or `NEMO_GYM_` or is not a shell
variable name, or when its value holds a NUL character: see
[Check the environment variables of a borrowed sandbox](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#check-the-environment-variables-of-a-borrowed-sandbox).
A `HOME` or XDG directory in `SandboxAccess.env` is the task's, which tool shells get.
`SandboxAccess.user` is not applied: OpenCode runs as the sandbox's default user.

The session path accepts one user task, optional system/developer text and
`instructions`. The user task may include images as base64 data-URI `input_image` parts,
alongside nonempty text. The adapter writes each image to `/tmp/nemo-gym-media/<sha256>.<ext>`
with `nemo_gym.sandbox.stage_media` and attaches it with `opencode run --file`. OpenCode shows
that path to the model, so naming the file by its content keeps the prompt the same across
rollouts of a task. In a borrowed sandbox these files remain after the session closes. OpenCode places the images, in order, before the task text and does
not use the `detail` setting. A session declares image input on the Gym model when the prompt has images or
when the agent configuration sets `image_input: true`. With image input declared, OpenCode also sends the model
images its tools return, such as task files it reads, and a text-only deployment rejects those requests. Without it,
OpenCode replaces such an image with an error text telling the model it cannot read images. Once an activation
declares image input, later activations of the session keep declaring it, because OpenCode resends earlier images
with the session history. Set `image_input: true` for a vision model whose tasks keep their images in the sandbox,
where the prompt has none. A session that declares image input also lifts OpenCode's image limits, so the model
gets each image's own bytes: by default OpenCode shrinks or re-encodes an image over 2000 px on a side or 5 MiB of
base64. A run on an endpoint with image limits can restore them with `attachment` in `opencode_config`, which
replaces the lifted limits; a limit it leaves out returns to OpenCode's default. OpenCode 1.19.6 and OpenCode 2 also
replace the oldest images of a request with a placeholder once its images pass 25 MiB, until 15 MiB remain; no setting
lifts this, and OpenCode 1.17.11 does not do it.
In a single-activation session, the timeout budget starts once the activation holds a
concurrency slot. Staging the activation's files, images included, spends it, OpenCode runs
for the rest, and a budget that runs out before launch fails the activation.
Images outside the user task and image URLs are rejected. Saved trajectories keep only the
text of each message, so they do not contain the images. Request `temperature` and `top_p` are applied to every OpenCode agent
(see [Owner extensions](#owner-extensions)). Gym agents read a request `max_output_tokens` as the
limit for each model call, as `simple_agent` does, and NeMo RL sets it on every row. It passes when
it is at least the configured `max_output_tokens`, OpenCode's limit for each call; a smaller value
returns 422. As in `simple_agent`, nothing limits the sum of output tokens over a session's calls. Other controls, history replay and
required direct-HTTP tool grants are rejected. MCP tool grants become OpenCode `remote` MCP servers, and the model sees
their tools as `<grant>_<tool>`. OpenCode writes characters other than letters, digits, `_` and `-` as `_`
there, and a tool under a name already taken replaces the earlier one without a word, so a seed refuses two
grants whose tools could share a name: one named as the other followed by `_` (`company` and `company_files`),
or two that differ only where OpenCode writes `_`. `mcp_tool_timeout_seconds` sets their connection and per-call
timeout; without it, OpenCode allows 30 seconds to connect and 60 seconds per call. A call still
fails after about 300 seconds, Bun's default `fetch` timeout. Before the first model call,
`required_mcp.mjs` checks
their status: a required grant that did not connect fails the activation, and an optional one is
reported as an `mcp_server_skipped` gap. A run that called the model but left no readable status
also fails, because nothing confirms its required tools; a run that failed for another reason keeps
that cause. Either failure answers 502, and its failure report selects a harness event of the
`agent` stage with the operation `opencode.mcp_connect`, so a caller can tell it from another 502.

A Harbor task can declare tools of its own: `[[environment.mcp_servers]]` and `skills_dir`, which the `harbor`
environment server leaves in `/tmp/.nemo-gym/task.json` in the borrowed sandbox. An OpenCode 1 session reads that
file at seed and declares `supports_task_tool_context`, so the environment server gives it such a task:

- Each MCP server of the task becomes an OpenCode MCP server under its own name, required like a required grant: a
  server with a `url` (`sse` or `streamable-http`) is a `remote` entry, which tries streamable HTTP and then SSE, and
  a `stdio` server is a `local` entry that OpenCode starts in the sandbox. A server a grant already names keeps the
  grant's connection and becomes required. The task's servers and the grants together follow the naming rule above:
  two of them whose tools could share a name refuse the seed.
- `skills_dir` is added to OpenCode's `skills.paths`, and that session may call the `skill` tool, which the default
  permission profile otherwise denies: the skills are part of the task. A profile written as one action
  (`permission: deny`) keeps that action for every other tool.

A declaration OpenCode cannot be given (a server without a name or endpoint, a relative `skills_dir`) refuses the
seed with a 422, and a file that cannot be read fails the seed, rather than run the task without its tools. A read
that succeeds on a later attempt keeps the sandbox provider's failure of the earlier one in the seed's failure report.
A session in a sandbox the adapter created has no such file. OpenCode 2 sessions do not read it yet and do not
declare `supports_task_tool_context`, so the environment server keeps refusing those tasks to them.

`context_window` and `max_output_tokens` are independent
config settings; leave room for the prompt in the served model's context. Request-level overrides
are not silently ignored.
Session `opencode_config` permits only `permission`, `tools`, a boolean `snapshot`, `attachment`, `compaction.auto`,
the compaction buffer (`compaction.reserved` on OpenCode 1, `compaction.buffer` on OpenCode 2),
`agent.build.steps` and subagents (below), preserving Gym capture.
Omit `snapshot` to keep OpenCode's default. Setting it to `false` disables its file snapshot
and undo history; record this setting when comparing benchmark runs.
OpenCode turns a `tools` map into base permission rules and merges `permission` on top,
so a later `permission` rule such as `"*": "allow"` re-enables tools that `tools`
disabled. Set `tools: null` (or `{}`) to make `permission` the only rule source; the
adapter then omits `tools` and passes `permission` exactly as given.
Setting `compaction.auto: false` keeps OpenCode from
summarizing the session and continuing from the summary, in model calls that training cannot join
to the scored call; a run that fills the context then ends with a context-limit error.
With automatic compaction on, OpenCode 1 still exits 1 after it compacts away a context overflow and finishes;
such a run, whose only error events name `ContextOverflowError` and whose last reply after the compaction summary
finished with `stop`, is classified from its messages rather than failed for its exit code.
`compaction.reserved` (a positive integer) is the token buffer OpenCode 1 keeps below `context_window`:
automatic compaction starts after a call whose tokens reach `context_window` minus this buffer. Unset,
the buffer is the smaller of 20000 and `max_output_tokens`. It moves only that trigger;
`compaction.prune`, which rewrites earlier tool output, stays refused. A session refuses a buffer of
`context_window` or more, which would compact after every call.
OpenCode 2 renamed the setting `compaction.buffer`; OpenCode 1.17.11 does not read that name, and 1.19.6 reads it
as `reserved`. The
agent's config refuses `compaction.reserved` on OpenCode 2 and `compaction.buffer` on OpenCode 1 when it
loads: validating the config reports it, the agent server does not start with it, and the local path
never runs with it. A seed refuses one set after the config loaded, with HTTP 422. The error says to
remove the other version's name and set this version's.
`agent.build.steps` sets the step limit of the `build` agent, which the session runs, for each
prompt. From the call at the limit on, OpenCode adds an assistant message to each request that
asks for a text answer. It still offers the tools, so a model that keeps calling them runs past
the limit. OpenCode counts each pass of its session loop toward the limit, compaction passes included,
and compaction does not restart the count. A response whose prompt reached the limit carries
`metadata.harness_step_limit_reached: "true"`. Token capture recognizes this message
(`nemo_gym.models.token_capture.harness_notes`) and joins the calls after it to the earlier calls of
the rollout.

Subagents. The default permission profile leaves OpenCode's `task` tool enabled, which starts a child session
with its own context; with no session configuration it offers OpenCode's built-in `general` and `explore`.
A session defines its own with `agent.<name>` entries whose `mode` is `subagent` (`description`, what the
primary agent is told about it; `prompt`; `steps`; `permission` and `tools`, its tool access) and hides a
built-in one with `agent.general: {disable: true}` or `agent.explore: {disable: true}`; any other agent
field (a model, sampling, OpenCode's own agent names) is refused, so a child runs on the session's model
with the request's sampling. A child's model calls are captured with the rollout's and the observations
report its session as a child invocation of the primary agent's (`parent_invocation_id`,
`spawned_by_tool_call_id`); which of them train, and how a child's context is reconstructed, is the
training framework's (Gym's local lineage treats a child's first call as a new root). The Agentic-VBench
training entry's `subagents.yaml` is an example.

Text, reasoning, tool results, partial output and usage come from the persisted
session tree. Unavailable artifacts or usage details are reported as observation
gaps.
If a step is stopped before OpenCode stores its usage, as when the agent timeout fires while a tool is
running, the response has no usage and a `model_call_usage_unavailable` gap records the message ID.
Reported API errors retain their classified cause for the Environment Server to decide grading and retries; worker and cleanup failures remain execution errors; explicit limits can retain
gradable partial output. A model server whose model request fails after it began its reply reports the failure as an
SSE error whose message starts with `HTTP <status>: `. The adapter classifies the error by the status in the message,
like an API error, with and without `verify_after_agent_error`: the response is `failed` and states the outcome
`model_request_error` with that status. The refusal of a request above the context window states no status in its
message and is not classified this way.
A turn that OpenCode ended with its own context overflow error (`ContextOverflowError`) is returned `incomplete`,
without an error, with the cause `model_context_limit` in `metadata.ng_agent_outcome`.
`SimpleResponsesAPIAgent.report_context_limit` writes that cause: see
[Report a cause; let the environment decide](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#report-a-cause-let-the-environment-decide).
The Environment Server verifies an `incomplete` response under every outcome policy.
For training, enable run-level and agent-level `token_id_capture`: Gym records each call's
prompt token IDs, generated token IDs and log probabilities at the model server, and a call whose backend returns
none leaves the capture incomplete. OpenCode’s session store supplies turn and tool evidence. On 1.19.6 and 2.3.2 the
recorded arrays were checked against the sampler's on single-turn calls; multi-turn lineage was not. Sandbox
observations use the shared
`FailureStage` vocabulary: execution is `agent`, while OpenCode’s own setup failure events use `seed`.
An existing failure stage is preserved when forwarded; scoring and retries belong to the caller’s outcome policy.

An `incomplete` response states `incomplete_details.reason: max_output_tokens` when the last reply ended at the
output-token limit. With `vllm_model`'s defaults, a request over the context window gets such a reply too: the model
server answers it with an empty `length` reply, unless `propagate_context_overflow_errors` or token-ID capture with
`parent_resolution: source_history` makes it forward the engine's refusal. The response of a run that ended at its
time limit, or on a context overflow that OpenCode reported as an error, has no `incomplete_details`; the root
invocation of the session's observations names that cause in `error_type`, as `timeout` or `context_limit`. A time
limit takes precedence over a last reply that ended at the output-token limit. OpenCode 1.17.11, 1.19.6, 2.2.7 and
2.3.2 record a reply that a content filter ended as an error, so that run fails and its response states no
`content_filter`. OpenCode 2 also fails a run after its third truncated reply in a row (see [OpenCode 2](#opencode-2)).

For local calls, OpenCode is installed on first use in a shared background-thread
task, without blocking the event loop. Failed installs can be retried. A configured `repo_dir` is
preserved; otherwise the temporary workspace is removed after the call. A local
working directory is not filesystem isolation. There is no bridge or execution-mode flag: a sandboxed benchmark
moves to this agent by changing its preset, as HLE and APEX Shortlist do.

`configs/profiles/benchmark.yaml` is a swappable profile for benchmarks whose Resources server supplies no sandbox,
such as HLE. It leaves `resources_server.name` unset (`???`), so Gym composes this agent onto the benchmark's own
agent instance, and each session creates its own sandbox through the `sandbox` provider. That sandbox must reach the
model server by address, so the profile sets `use_absolute_ip: true` and keeps the head server and the agent itself
on `127.0.0.1`: the head server's config endpoint is unauthenticated, and an unseeded request to the agent runs the
harness on the Gym host. The profile sets the sandbox's lifetime (`ttl_s`), which OpenSandbox otherwise ends after
10 minutes. Supply the image in `sandbox_config.image`; set other `sandbox_config` keys under the profile's own
instance name, `opencode_agent.responses_api_agents.opencode_agent.sandbox_config`. It sets `network_access: model_only`,
so the sandbox reaches only the model server; a search preset overrides it with `model_and_tools`. A restricted
sandbox cannot download OpenCode, so supply `sandbox_executable_path` and `sandbox_executable_sha256` for a binary
in the image.

`configs/profiles/offline_science.yaml` builds on `benchmark.yaml` for the offline scientific presets
(`benchmarks/hle/opencode.yaml`, `opencode_search.yaml`, `benchmarks/apex_shortlist/opencode.yaml`). It runs the
offline science image's pinned OpenCode binary with a 32,768-token output cap in a 229,376-token context, the
scientific-tools system prompt and subagents denied, and binds only the model server to the address sandboxes reach
(`absolute_ip_server_types`). The HLE README lists how it differs from the deprecated preset.

HLE, HLE Diamond, GPQA and APEX Shortlist need no Environment Server setting: their judges serve no tools, so their
Environment Servers grant the agent none. This agent rejects a required `direct_http` grant with a 422, so a
benchmark whose Resources server serves its tools over direct HTTP does not pair with it.

## Task-container settings

These sandbox-session settings are off by default. They run OpenCode the way a harness started in
the task container runs it, for benchmarks that grade such a harness. Local calls ignore them except
`interleaved_reasoning_field` when using a model server. OpenCode 2
sessions refuse `reasoning_effort`, `interleaved_reasoning_field`, `output_token_policy`,
`declare_model_limits` and `argv_prompt_quoting`, which set OpenCode 1's provider configuration and launch.

- `reasoning_effort`: sent as chat `reasoning_effort` on every request (the model's `reasoningEffort`
  option), e.g. `max`. A task that sets `reasoning_effort` in its `metadata.chat_template_kwargs` (a JSON object as a
  string, as rows of single-turn environments carry a per-task effort) overrides it for its session, as request
  `temperature` and `top_p` override sampling. Any other key there is refused (422), as is a task effort in an
  OpenCode 2 session.
- `interleaved_reasoning_field`: the assistant-message field that replays each turn's reasoning
  (default `reasoning_content`; set the field the endpoint reads, e.g. `reasoning`). `null` omits the adapter's
  default field on supported paths (OpenCode 1 sandbox sessions and local calls through a model server; OpenCode 2
  sandbox sessions refuse it as noted above). By default (`separate_reasoning_in_chat_replies: false`), Gym's
  `vllm_model` serves reasoning inline in `content`, so OpenCode replays the field empty; under token capture with
  `parent_resolution: source_history` that empty field stops each call from chaining to the one before it, so set
  `null` there. When `separate_reasoning_in_chat_replies: true`, reasoning is served only in `reasoning_content`
  without inline `<think>`, so setting `null` would drop prior reasoning and break `source_history`.
- `output_token_policy: remaining_context`: requests carry no `max_tokens`, so the endpoint chooses the
  output budget from the context left (default `fixed`: `max_output_tokens`).
- `declare_model_limits: false`: the model's size stays unknown to OpenCode, so it compacts only when
  the endpoint reports a context overflow (default true: `context_window` and `max_output_tokens`).
- `allow_root_workdir`: accept a task working directory of `/` (images without a `WORKDIR`); the
  runtime and session files then sit under `/tmp` inside it, as a harness's own files do there.
- `argv_prompt_quoting`: send the instruction as `opencode run` builds it from one argv word, which is
  what a model sees when a launcher passes the instruction as an argument: wrapped in double quotes,
  inner quotes escaped, when it contains a space.
- `raise_oom_score_adj`: make OpenCode and its tools the memory-cgroup OOM killer's preferred victims
  (`oom_score_adj` 1000, or 0 when the sandbox starts below zero), not the exec daemon or the supervisor.
- `report_agent_sandbox_oom`: return a `failed` response of the failure kind `provider_oom_killed` for a
  run whose whole sandbox the provider reports killed at its memory limit while OpenCode ran, so that the
  Environment Server's `agent_outcome_policy` decides the episode. By default the provider's failure is
  raised as the run's error, and the episode is not verified. The response has the fields of
  [Report a sandbox killed at its memory limit](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#report-a-sandbox-killed-at-its-memory-limit)
  and keeps the metadata of OpenCode's other responses. In a continuation session it also holds the
  activation's observations.
- `verify_after_agent_error`: return a failed run (a nonzero exit, an error on the last assistant turn, no
  terminal assistant result) as a gradable `failed` response (`incomplete` at the deadline; the error is
  in `metadata.graded_agent_error`), as Harbor grades after any agent exit, when cleanup is confirmed, the
  harness runner started OpenCode (not its own exit 125, 126 or 127), the required Gym MCP tools connected
  and were confirmed, a model step ran or OpenCode ran until its time limit, the run's output was captured,
  neither the last assistant turn's error nor an error event OpenCode printed is a transient model-endpoint
  failure (a retryable API error, 429 or 5xx, or a lost connection) and the sandbox still runs and answers
  a command. A model error OpenCode reported itself (an API error, a failure that the model server reported
  inside its reply, or context overflow on a completed turn) is not graded here: it keeps its classified
  cause (`ng_agent_outcome`) for the Environment Server's outcome policy. If the endpoint rejected the last
  request of a failed run returned for grading, the response preserves the provider's message in `error.message`
  and carries `model_request_error` and the HTTP status alongside `graded_agent_error`. For these rejections,
  the default policy verifies HTTP 400, 413 and 422, retries 408 and 425, and skips verification for other
  4xx responses that reach this path. A retry can start a full episode in a fresh sandbox.
  For confirmed HTTP 401 or 403 refusals, Harbor reports `provider_credentials_rejected`. With
  `require_complete=true`, the run stops without an aggregate score. After fixing the credentials, resume
  to retry the affected episodes and reuse completed results. An explicit `fail` policy keeps a refusal terminal.
  `agent_outcome_policy.by_status_code` overrides these actions. A task-folder run that enables
  `forward_configuration_refusals` reports a 400 for invalid run settings as `model_request_rejected` and skips
  verification. Other execution errors are retried.

## Prompt date

OpenCode 1 writes `Today's date: <date>` into the `<env>` block of its system prompt on every model call. When a
session runs past midnight, that line changes near the start of the prompt, so the model endpoint can no longer
reuse its cached prompt prefix (the attention state it computed for the tokens before the change) and recomputes
the whole conversation. Every session that crosses midnight does so at the same moment.

`cache_prompt_date: true` (sandbox sessions; off by default) stages `cached_date.mjs`, which rewrites that line to
the first date the session rendered, for every model call of the session, subagents included. Nothing else in the
system prompt changes, and the date keeps OpenCode's format and the sandbox's time zone, so after midnight the model
sees that first date. Each activation runs its own OpenCode process, so the plugin saves the date beside itself in
the session root (`cached-date.txt`), where later activations of a multi-turn session and a relaunch after a
checkpoint restore read it. A new session, including one that imports an exported session, renders its own date. If
the date cannot be saved, the process still keeps it for its own calls. OpenCode 2 has no hook that rewrites its
system prompt, so OpenCode 2 sessions refuse the setting. Local calls ignore it.

## Configuration compatibility

The shipped YAML now uses `model: ${policy_model_name}`, `thinking: true` (the class
default), a 10,800-second run timeout, and no Resources binding. Local `/run` callers
must supply `resources_server`; direct `/v1/responses` callers do not need one.
Class defaults and explicit local overrides remain available. Sandbox creation
requires an explicit provider when Resources supplies no sandbox. Installation and
close timeouts use `sandbox_install_timeout_seconds` (600) and
`session_close_timeout_seconds` (60).

Local request handling is preserved for existing callers; session requests use the
stricter, single-activation contract described above. The intentional differences are:

| Setting | Local CLI | Sandbox session |
| --- | --- | --- |
| System text | Prepended to the user prompt; request `instructions` is not applied | Config/system/developer text and request `instructions` form an instructions file |
| Provider name | `nemo` | `nemo_gym` (internal alias for the same Gym model server) |
| `env`, `extra_args`, custom `command` | Applied | Rejected at seed, not silently ignored |
| Request controls | Existing local compatibility behavior | `temperature` and `top_p` applied with OpenCode 1.17.11 and 1.19.6; `max_output_tokens` (a per-call limit) accepted when at least the configured limit; other controls rejected explicitly |

Both paths honor configured `thinking`, and both OpenCode 1 sandbox sessions and local
model-server calls honor `interleaved_reasoning_field` (default `reasoning_content`; `null`
omits the adapter's default field; OpenCode 2 sandbox sessions refuse non-default values).
Different prompt placement can affect results; this integration does not establish
local/session score parity or migrate existing benchmark defaults.

## Multi-turn continuation

Seed an owned or borrowed sandbox session with `continuation: {mode: resume_harness_session}`.
Call the existing `/v1/responses` endpoint with an ordinary Responses request and
`x-ng-agent-activation: 1`, then increment the header for each new user message.
Use the session cookie returned by seed. Checkpointed calls require the
`/ng-rollout/<id>` URL prefix. When checkpointing is disabled, the prefix is optional.
Whenever supplied, it must match the seeded episode. For example, after saving the seed cookie:

```bash
curl -b cookies.txt -H 'Content-Type: application/json' \
  -H 'x-ng-agent-activation: 1' \
  -d '{"input":"Implement a first version","metadata":{"agent_timeout_sec":"60"}}' \
  http://localhost:8000/v1/responses

curl -b cookies.txt -H 'Content-Type: application/json' \
  -H 'x-ng-agent-activation: 2' \
  -d '{"input":"Correction: handle empty input","metadata":{"agent_timeout_sec":"60"}}' \
  http://localhost:8000/v1/responses
```

Only the new user input is sent on each call. The adapter resumes the same OpenCode
session, retaining HOME, OpenCode history and compaction state. Runtime installation
happens once at seed using the existing installer. Identical retries join or replay
the original response; conflicting inputs, skipped indices and concurrent new
activations fail. Input validation runs before an index is consumed. When the activation's
budget runs out before the first process launch, the next activation can still start the
conversation. A sandbox error while staging prompt images fails the activation instead.
Retry state is process-local and retained for the session lifetime, without crash recovery.

The existing `metadata.agent_timeout_sec` budget is capped by the configured timeout.
For continuation it includes directory preparation, queueing, input staging and the
OpenCode model/tool loop. Cleanup has its own configured bound. The response uses
ordinary `status` and `incomplete_details`; timeout and OpenCode permission-denial
evidence are recorded on the activation's invocation. Session instructions cannot
be replaced by later inputs.

Each response carries the activation's `_ng_agent_observations` and `_ng_trajectory`.
Output and usage include only new work. Each invocation records its `activation_id`
and `harness_session_id`; response metadata also reports `harness_session_id`.
Every trajectory turn carries its activation. The OpenCode header plugin namespaces
`X-Session-Id` by the staged activation identity, including
child invocations, so captured model calls join to the activation that made them.
Close fences new work and returns cumulative observations, trajectory and cleanup
confirmation. A final negative termination receipt fails the activation and skips
verification; close releases the borrowed connection with `cleanup_confirmed: false`.
The task sandbox remains available to its owner for verification or teardown.

By default (`return_session_trajectory: true`), the close of an ordinary single-turn session also
returns the session's trajectory (one turn per saved assistant reply, compaction summaries
excluded), so rollout collection joins captured calls to those turns, the harness evidence checks
match each model call to its step, and the summary call stays on the compaction record. With
`false`, collection builds one turn per captured call with no message ID, so every call is reported
as an unmatched assistant message and the summary call of a compaction is counted as a step too.

### Offline sandbox runtimes and native model identity

For a sandbox without runtime-download egress, set `sandbox_executable_path` to
an existing sandbox-visible OpenCode binary and `sandbox_executable_sha256` to its
SHA-256. Seed verifies bytes and version before copying it into the adapter cache.
`sandbox_path_prefix` adds executable directories for installation and
CLI/tool subprocesses while retaining the image PATH. These paths must already
exist; the sandbox owner supplies mounts or image contents.

`sandbox_model_id` selects the native OpenCode model ID. It defaults to the existing
`dummy_model` compatibility alias. Benchmarks can set the native ID to retain
family-specific prompts, tools and defaults behind a Gym model route; the route
still controls the actual provider/model. Native ID changes can affect scores.

## Owner extensions

These sandbox-session settings are off by default; unset, sessions behave as described
above. Local calls do not use them. Each is general-purpose: the sandbox owner (usually
the Resources Server that lends the sandbox) supplies the files, and the adapter stages,
checks or reads them without any benchmark-specific logic. Seed refuses an unusable
setting or owner-supplied input with `AgentSeedRejectedError`, a terminal 422, so the
episode fails once with the reason; a failure a retry can fix stays a 5xx. In the
sandbox, their checks, staging, import and export need only a POSIX shell and coreutils
(`sha256sum`, and `tar` for an archive); the agent server reads OpenCode's session store
and checks archive members itself. OpenCode's `export` and `import` get
`sandbox_path_prefix` ahead of `PATH`, as `run` does.

### Request sampling

A request's `temperature` and `top_p` reach every model call OpenCode makes for the
activation. OpenCode 1.17.11 and 1.19.6 give each agent its own sampling and none inherits from
`build` (`title` fixes temperature 0.5), so the adapter sets both on all built-in agents:
`build`, `plan`, `general`, `explore`, `compaction`, `title` and `summary`. An agent
name OpenCode does not define would add an agent, so the list is version-specific: with
another `opencode_version` (swe_together pins 1.15.13), a request `temperature` or `top_p`
returns 422, as it did before the adapter applied request sampling.
OpenCode sends `temperature` only for models that declare the capability, so a request
temperature also sets `temperature: true` on the adapter's model entry. Without these
fields the generated configuration is unchanged. Non-finite values return 422.

### Owner-staged plugins

`plugins` lists absolute sandbox paths of OpenCode plugin files staged by the sandbox
owner. They load after Gym's own plugins (the observability header plugin when model-call
capture is on, then `task_environment.mjs`), in the given order, in every activation.
Seed checks that each path is a regular file and returns 422 otherwise. Their correctness
is the owner's responsibility: OpenCode logs a plugin that fails to load and continues,
so a plugin that matters must fail closed through its own receipt, as
`task_environment.mjs` does with `task-environment.ready`. A session refuses the adapter's
`env` setting, but OpenCode and its plugins run with the sandbox's environment, which its
owner sets (`sandbox_config.env`, or `opencode_search`'s `episode_sandbox_env`); a variable
the adapter sets itself, such as `HOME`, an XDG directory or `OPENCODE_CONFIG_CONTENT`,
takes the adapter's value. An owner that cannot set the environment can put a plugin's
settings in files beside it (`import.meta.url`).

### Pinned offline runtime bundle

The OpenCode binary is pinned with `sandbox_executable_path` and
`sandbox_executable_sha256` (see
[Offline sandbox runtimes and native model identity](#offline-sandbox-runtimes-and-native-model-identity));
a binary that fails its checks is a retryable setup error. ripgrep and the plugin
dependencies, which OpenCode would otherwise download at runtime, are pinned alike: an
existing file inside the sandbox (`sandbox_<item>_path`, for example on a mounted cache or
staged by the sandbox owner), plus `sandbox_<item>_sha256`, which is required with the
path and is the only way to set one. The adapter copies the file, hashes the copy and
uses only those bytes. A digest or health-check mismatch fails seed with 422. A missing
file, or a health check that times out or is ended by a signal (such as the OOM
killer's), is a retryable setup error.

| Item | Fields | Where it goes | How to build it |
| --- | --- | --- | --- |
| ripgrep | `sandbox_ripgrep_path`, `sandbox_ripgrep_sha256` | `XDG_CACHE_HOME/opencode/bin/rg` in the session's private directories, where OpenCode 1.17.11 and 1.19.6 look after `PATH`; it stays off task shells' `PATH`. Must answer `--version`. Replaces the installer's package install and the agent server's upload (`sandbox_ripgrep_upload`) | ripgrep 15.1.0, which OpenCode 1.17.11 and 1.19.6 would download (`ripgrep-15.1.0-<arch>-unknown-linux-musl`) |
| Plugin dependencies | `sandbox_plugin_dependencies_path`, `sandbox_plugin_dependencies_sha256` | Unpacked into `XDG_CONFIG_HOME/opencode` before launch by the sandbox's `tar`, once the agent server has checked a download of the verified copy: members must be files, folders or links that stay inside it, no member path or link target may pass through a link, and none may carry setuid, setgid or sticky bits; npm's `node_modules/.bin` links pass | See below |
| Plugin dependency packages | `sandbox_plugin_dependency_packages_dir` | Instead of that archive, the npm tarballs that `plugin_dependencies/<version>/packages.sha256` lists for the configured release, each in that folder as `<SHA-256>.tgz`. Each is checked like the archive, may hold only files and folders under one top folder, and unpacks without it at its `node_modules` path, and the release's `package.json` and `package-lock.json` follow. Suits a store that mirrors npm tarballs | See below |

With any plugin configured (the adapter always configures `task_environment.mjs`),
OpenCode 1 installs `@opencode-ai/plugin` of its own release into its config directory at every start
unless `node_modules` exists and `package-lock.json` lists every dependency in
`package.json`. Each session has a fresh private config directory, so without the bundle
every start downloads about 63 MB from the npm registry; offline, start stalls about
70 s before the install fails. A bundle serves only the release it was built with. To build the
archive, start the configured OpenCode release once online with a fresh `XDG_CONFIG_HOME` and any
plugin configured, then archive that directory's dependency files:

```bash
tar -C "$XDG_CONFIG_HOME/opencode" -czf opencode-<version>-plugin-dependencies.tar.gz \
  package.json package-lock.json node_modules
sha256sum opencode-<version>-plugin-dependencies.tar.gz
```

An `rg` already on the task `PATH` takes precedence over the pinned copy, as in stock
OpenCode.

### Repository project config

Sessions ignore the task repository's OpenCode project config and instruction files
(`AGENTS.md` or `CLAUDE.md`, `opencode.json`, `.opencode/`) unless `session_project_config`
is set. With it, the run reads them as OpenCode does when started in that repository; the
configuration Gym passes is merged last and still takes precedence. A repository can then
add instructions, agents, plugins or tools, so set it only for task repositories you would
run OpenCode in yourself. Export and import never read project config.

### Compaction summaries in the output

By default, a session's response output includes OpenCode's compaction summaries. A summary is
an assistant message like any other, so when a run ends on a compaction, a verifier that grades
the last assistant text gets the summary instead of an answer. With
`exclude_compaction_summaries: true`, the output leaves out each assistant message that
OpenCode marks `summary: true` or that its `compaction` agent wrote. The compaction record in
the observations keeps the summary text either way. The response usage counts the summary calls
whatever the setting.

### Session exports

`export_dir` is an absolute sandbox directory chosen by the sandbox owner, outside the
adapter's `/tmp/nemo-gym-opencode*` storage and outside the task workdir: seed refuses one
that is the workdir, inside it or above it (422 when the paths show it, a setup error
when only resolving links in the sandbox does). After harness termination is confirmed
and before the session directory is removed, each activation's capture writes there:
- `sessions.json`: the stored session tree, `[{"id", "parent_id"}]` in creation order,
  written first so the owner can tell a failed export from an absent session;
- `<session id>.json`: `opencode export <session id>` for the root and every child
  session, each written atomically. A stale copy is removed before each export;
- `<root id>.events.jsonl` (`<root id>.activation-<n>.events.jsonl` in continuation
  sessions): the run's `--format json` event log, when one exists.

The session tree comes from the session store that the agent server copies out for the
capture. Each session is exported by a command of its own, with the session's private
directories, from the task workdir, without the run's configuration, so no plugin loads
again. An export counts only if OpenCode exits 0 and writes a JSON object. Writing shares
the capture step's budget (`session_close_timeout_seconds`) and ends a tenth of it early;
the provider stops an export still running then. A failure, including an exhausted
budget, never fails the activation or blocks release: it is reported as an
`export_dir_write_failed` observation gap whose detail names each failed session and
why. Files the model's tools can reach are not a trusted
channel; pick a fresh directory. The owner can then grade OpenCode's own transcript
after agent close. In a borrowed sandbox the files last until the owner stops it:
`opencode_search`, for example, copies them to its host at verify, before it stops the
sandbox, when `episode_export_copy_dir` is set. In a sandbox the agent owns, the files
last only as long as the provider keeps the sandbox's files after close: a provider that
deletes the sandbox deletes them too.

### Session import

`session_import_path` is an absolute sandbox path where the owner may stage an OpenCode
session export. If the file exists at seed, the adapter runs `opencode import` with the
session's private directories, without plugins, from the task workdir with `PWD` set to
it: OpenCode binds an imported session to the importing process's directory, and a
session imported elsewhere runs its tools there and can hang. The agent server then reads
the imported session from a copy of the session store. The first activation then
continues that session with `--session`, and the imported messages are passed as
`previous_message_ids`, so they stay out of output, usage and the trajectory, as in
multi-turn continuation. A missing file leaves the session unchanged. An export OpenCode
cannot import, or one that does not yield exactly one root session, fails seed with 422;
an import that times out or is ended by a signal is a retryable setup error.

### Working directory

OpenCode takes its directory from `PWD` before the process working directory. `run`,
`export` and `import` all start in the task workdir with `PWD` set to it (for `run`, the
harness runner's `cd` sets it), so all three bind the session to the same directory.

## OpenCode 2

OpenCode 2 is the rewrite of OpenCode that upstream (`anomalyco/opencode`) releases as 2.x: npm `@opencode/cli`
and the `opencode-linux-*` assets of its GitHub releases, which the npm package `opencode-ai` (1.x) no longer
tracks. Setting `opencode_version` to a 2.x release selects it; the adapter pins 2.3.2. The default is OpenCode 1.19.6.
Existing explicit pins at 1.17.11 and 2.2.7 remain available. To run a recipe on OpenCode 2, set the version
on its agent instance:

```yaml
opencode_agent:
  responses_api_agents:
    opencode_agent:
      opencode_version: "2.3.2"
```

The version is a setting of `opencode_agent`, like the permission profile, not a separate agent variant.

The session contract, the sandbox lifecycle, the settings and their checks are shared. What OpenCode 2 changed is
handled in `opencode2/`:

- **Installation.** The installer verifies each OpenCode 2 download against its SHA-256. Gym includes digests for
  2.2.7 and 2.3.2 and looks up other 2.x releases on GitHub. If the release has no published digest for the task
  platform, supply a binary with `sandbox_executable_path` and `sandbox_executable_sha256`.
  OpenCode 2 prints `opencode v2.3.2` for `--version`. It installs no plugin
  dependencies, so `sandbox_plugin_dependencies_path` is refused. ripgrep is found as in OpenCode 1. The
  OpenCode 1 provider and launch settings of [Task-container settings](#task-container-settings) are refused too.
- **Processes.** Every command runs with `--standalone`: without it, OpenCode 2 joins (or, for `session export`
  and `session import`, starts) a background OpenCode service with that service's configuration. Each run's
  private server exits with the CLI.
- **Configuration.** The adapter writes OpenCode 2's schema for the provider, model, plugins, MCP servers and image
  limits. The session's `opencode_config` keys keep their OpenCode 1 form, which OpenCode 2 migrates: `bash` rules
  apply to its `shell` tool and `task` rules to `subagent`; `attachment` becomes `media`, and the boolean `snapshot`
  becomes `snapshots`. The compaction buffer is
  the exception: set `compaction.buffer`; the config refuses `compaction.reserved`. OpenCode 2 assumes image input for
  a model it does not know, so a text-only session declares `capabilities.input: ["text"]`.
- **Plugin.** OpenCode 2 loads plugins from directories through a new API, so `opencode2/plugin/index.js` replaces
  the three OpenCode 1 plugin files. It gives tool shells the task's HOME and XDG directories, applies request
  `temperature` and `top_p` to every model call (OpenCode 2 accepts per-agent sampling but does not apply it),
  checks MCP grants before the first model call, sets `X-Session-Id`, and removes the tools OpenCode offers only
  through Code Mode (see Tools below). Owner `plugins` must be OpenCode 2 plugin directories.
- **Model-call identity.** OpenCode 2 names a reply only once its response starts streaming, after the request is
  sent. With model-call capture on, the plugin sends a label of its own in `X-OpenCode-Assistant-Message-Id`
  and records which reply it became; Gym's records name each reply by that label (`msg_gym_...`), so captured
  calls join to their turns. A call retried before any output keeps its reply under a new label, and the reply
  takes the last one, so the call whose response it holds joins it. Compaction calls carry no label, so they are
  not joined to their compaction record (each compaction carries `compaction_model_call_boundary_unavailable`).
  The labels read at earlier captures still apply when the label file cannot be read, and that capture carries
  `model_call_labels_unavailable`.
- **Session store.** OpenCode 2 keeps sessions in new tables (`session_v2`, `session_message`). The capture copies
  the store out as before, and `opencode2/store.py` translates it into the OpenCode 1 tables that the trajectory,
  observation, usage and outcome readers parse. A record it cannot translate (a message, content or status type
  that 2.2.7 does not save in a headless run) is named in a `harness_records_untranslated` gap instead of being
  dropped silently.
- **Exports and imports.** `export_dir` holds `opencode session export` output, OpenCode 2's own format with one
  session per file. `session_import_path` takes an OpenCode 2 export, imported with `session import --directory`
  into the task workdir; OpenCode 1 exports cannot be imported.

What OpenCode 2 does differently, and a recipe may notice:

- Tools: `shell`, `read` (also lists directories), `write`, `edit`, `glob`, `grep`, `subagent`, `question`,
  `skill`, `webfetch` and `websearch` (the default permission profile hides the last two). Code Mode is off: the adapter denies its `execute` tool after
  every other `permission` rule, and the plugin removes the tools OpenCode offers only through it (OpenCode's own
  sessions, worktrees, models, automations, which 2.2.7 calls schedules, artifacts, MCP resources and MCP events),
  which OpenCode 1 did not offer. `todowrite` is off in OpenCode 2 releases. MCP grants are direct tools named `<grant>_<tool>`
  (`codemode: false`).
- A tool call that a permission rule denies fails with an error the model reads, and the run continues; OpenCode 1
  ended the run's turn on a rejection, which the adapter reported as `permission_denied`.
- At the `agent.build.steps` limit OpenCode 2 adds the same note as OpenCode 1 and also sets `tool_choice: none`,
  so the model must answer in text. Compaction does not count as a step.
- Prompt images follow the task text, and their sandbox paths are not shown to the model. The adapter lifts
  OpenCode 2's image limits and turns off its resizing (`media.image.auto_resize: false`), which otherwise also
  re-encodes a large PNG as JPEG. OpenCode 2 itself caps a file its `read` tool opens at 20 MiB and trims the
  oldest images when one request carries more than 25 MiB of them.
- A provider error is translated to OpenCode 1's: an HTTP status becomes an `APIError` with `statusCode`, a
  transport failure a retryable `APIError`, and a provider rejection of an over-long prompt a
  `ContextOverflowError`. OpenCode 2 retries 429, 408, 409, 5xx and transport failures itself, up to 10 times.
  When a stream breaks after output started, it saves the error on that step and continues with a new one; that
  step keeps the error as `recoveredError`, and only an error on the last reply fails the run.
- After a reply truncated at `max_output_tokens`, OpenCode 2 asks the model to continue, twice; a third truncated
  reply ends the run with an `output-limit` error and exit code 1, which the adapter reports as a failed run. With
  OpenCode 1, a run whose last reply was truncated is reported as incomplete (`max_output_tokens`).
- With `mcp_tool_timeout_seconds` unset, an MCP call may run for OpenCode 2's default of 12 hours.
- From 2.3.0 the `subagent` tool always runs the child session in the background: the call returns at once, and the
  child's report reaches the parent later as a message of its own. On 2.2.7 the call waited for the child. A run
  still ends only after its children are done.
- 2.3.1 added background compaction summaries, on by default: as the context nears automatic compaction, OpenCode
  writes the summary in extra model calls and holds it in its process until compaction is due. Each run of a session
  is a separate process, so the adapter sets `compaction.background: false` (2.2.7 ignores it), and OpenCode 2
  compacts as 2.2.7 does.

Local calls (unseeded requests and `/run`) download the pinned Linux release into `.opencode_runtime/<version>`
of this directory; on another host, set `command` to an OpenCode 2 binary. A download that waits 60 s for data or
takes longer than 10 minutes fails, and a later call retries it. Local calls run with the sandbox sessions'
isolation and a fixed title, so OpenCode 2 makes no model call outside the rollout.

## Partial-rollout checkpoints

With checkpointing on, a one-activation session in a sandbox the agent borrows takes part in partial-rollout
checkpoints (`checkpoint_mode = "exported"`). With checkpointing off, none of this applies and the setup above is
unchanged.

```yaml
checkpoint:
  enabled: true
  control_auth_token: <token>
  state_dir: /shared/<job-id>/checkpoint-state  # required by servers that checkpoint sandboxes

opencode_agent:
  responses_api_agents:
    opencode_agent:
      sandbox_session_root: /tmp/nemo-gym-opencode-sessions
      checkpoint_pause_allowance_seconds: 3600
```

| Setting | Default | Constraint |
| --- | --- | --- |
| `sandbox_session_root` | `/tmp/nemo-gym-opencode-sessions` | Must be on storage the sandbox snapshot covers. Each session keeps its supervisor files and OpenCode's HOME and data, with the saved conversation, in a directory under it. A restore that does not find the conversation starts the task afresh. |
| `checkpoint_pause_allowance_seconds` | `3600` | Bounds the time a launch spends paused (see "Pause limits"). Size it to cover the longest checkpoint commit. `0` extends nothing and sets no limit on one pause. |
| `sandbox_model_relay_port` | `18431` | Sandbox port of the model relay, on providers whose snapshots keep processes. |

- **At a checkpoint** the activation parks and OpenCode is paused in place: the process supervisor sends `SIGSTOP` to
  every process the launch reaches and `SIGCONT` once the checkpoint resumes. Nothing is copied; the resources server
  snapshots the sandbox. Paused time does not count against `timeout`.
- **If a pause is not confirmed**, OpenCode is stopped first and the activation parks after the stop, so the snapshot
  holds no running launch. After the checkpoint OpenCode is relaunched in a new `launch-K` directory under the session
  root. A pause or continue request that fails in transport is sent again first (4 and 3 attempts in all, the delay
  doubling from 1 s). A continue that still fails ends in the same stop and relaunch.
- **A stop** sends TERM and, after the grace period (a third of `session_close_timeout_seconds`), KILL.
  `opencode run` does not exit on TERM: measured with 1.17.11, it finished its running tool and made another model
  call. A stop of `opencode run` therefore waits out the grace period and ends in KILL.
- **Pause limits.** `checkpoint_pause_allowance_seconds` extends the provider's deadline for a launch's command; a
  launch paused for longer than that fails the execution. One pause that lasts longer than the allowance makes the
  supervisor end OpenCode as at its time limit (`--max-pause`; the receipt records `timed_out` and `pause_expired`),
  so OpenCode is not left paused if the agent server dies during a checkpoint. That limit counts the supervisor's
  polls, so time the sandbox itself does not run during a snapshot is not counted.
- **Clocks.** A pause stops OpenCode's processes, not their clocks. A tool that runs across a pause sees the paused
  time, so its timeout can fire when OpenCode continues: the shell tool's timeout (two minutes by default), an MCP
  tool timeout, or a `timeout N` the model wrote. Model calls wait at the model server and are not affected.
- **After a crash** nothing is continued: the restore forks the sandbox snapshot, the Environment Server seeds the
  session again, and the agent re-binds the session to the fork, installing again any runtime or helper file the
  snapshot lacks. A re-sent activation gets the reply the session already gave only when it is the same request;
  a different request under that activation index, or an index out of order, is a 409. Otherwise OpenCode is
  relaunched.
- **A relaunch reprompts the saved conversation** when it starts with the task's prompt and the model answered at
  least once: `reprompt_opencode.sh` starts `opencode serve` and re-posts the last user message with empty `parts`, so
  no user turn is added. Otherwise OpenCode starts the task afresh from the original prompt in a fresh data
  directory, the saved conversation is set aside (`data.set-aside-N`), and the reason is logged.
- **A conversation that cannot be used.** One that cannot be downloaded from the sandbox is read again (3 attempts)
  and then fails the activation; it may be intact, so it is not set aside. One that downloads but cannot be parsed is
  set aside, and the task starts afresh.
- **Interrupted tool calls.** A relaunch after a stop or crash in the middle of a tool call shows the model
  `[Tool execution was interrupted]` as that tool's result (OpenCode's own text), while the command's partial effects
  stay in the sandbox. Such a rollout is kept, not masked. Its observations carry the gap
  `tool_call_interrupted_by_relaunch`, which a trainer can filter on.
- **Permissions.** `opencode run` rejects permission requests. The reprompt helper rejects them the same way, so a
  relaunch behaves like a first launch for configs with `ask` rules.

On a sandbox whose snapshots keep its processes (an AgentENV memory snapshot, `capabilities.snapshot_keeps`), nothing is
relaunched when it need not be:

- **At a checkpoint** OpenCode keeps running: the supervisor holds the pause without signalling anything, and OpenCode's
  model calls wait. OpenCode reaches the model through a relay in the sandbox (`nemo_gym/agents/utils/model_relay.mjs`, on
  `127.0.0.1:sandbox_model_relay_port`), which holds new calls while a pause is open. OpenCode's own binary runs it
  as Bun (`BUN_BE_BUN=1`, set for the relay alone), so the relay needs nothing from the task image.
- **After a crash** the restored sandbox is still running the launch. The re-bind checks, in one command, that its
  supervisor, its held pause and its relay survived. If so, the activation points the relay at the replacement
  attempt's model URL, continues the pause and waits for the launch to finish: the relay re-sends the call the
  checkpoint cut, byte for byte, and OpenCode sees only a slow call. A launch that had already ended is only collected,
  and its relay is left alone; one that a stop ended, or whose held pause expired before the take-over, is relaunched.
  If the check cannot run twice, the re-bind fails and its retry checks again. Otherwise the launch is killed, nothing
  of it continuing, and relaunched as above; so is a launch when it or the replacement attempt has MCP tools
  (configured or granted), since a running process keeps the MCP servers it was launched with. A kill or stop that
  cannot be confirmed fails the re-bind or activation that asked, so nothing is relaunched beside the launch; a close
  goes on, and the sandbox's owner stops the sandbox.
- **If the relay does not come up** OpenCode calls the model server directly, and a restore relaunches it; this is logged
  as a warning (`relay_unavailable`), since every image can run the relay.
- **The wall clock** is the provider's to keep: OpenCode orders a conversation by message IDs it makes from the clock,
  so a clock that jumps while OpenCode runs can put a message out of order. On AgentENV set the provider's
  `snapshots.keep_guest_clock`, and a restored sandbox continues from the clock its snapshot was taken at.

The agent logs `OpenCode resumed in place:` once a take-over has continued the launch, and `OpenCode cannot resume
in place:` and `OpenCode abandoned a restored launch:`, all at WARNING, except that for a checkpoint taken before the
launch's relay started (`relay_gone`) or a launch with MCP tools (`mcp_tool_grants`) the last two are at INFO.

These sessions are restart-only, so their episodes start over after a crash: sandboxes the agent owns, multi-turn
continuation sessions, sessions that continue an imported conversation (`session_import_path`), and OpenCode 2
sessions (the reprompt uses OpenCode 1's server API and store). Local calls (unseeded requests and `/run`) are
restarts too.

A checkpointed session's reply carries `metadata.harness_launches`, the number of OpenCode launches for the
activation: `"1"` means no checkpoint or crash caused a relaunch. The session's checkpoint export keeps one record
per launch: `launch`, `reprompted`, `interrupted_tool_calls`, `outcome` (`finished` or `stopped`), `return_code` and
`paused_s`, the time the activation has spent parked so far. The record of a launch that a restore brought back and the
activation took over where it was also has `resumed_in_place: true`.


### Task-local policy model sidecar

For a borrowed task sandbox, `model_sidecar` serves the policy model from a sidecar of that sandbox, as for
mini-SWE. OpenCode 1 and OpenCode 2 use the sidecar URL, including the episode's rollout prefix. Local execution is
rejected. [Sandboxes](../../fern/versions/latest/pages/infrastructure/sandbox/index.mdx#model-server-sidecar) has the
requirements and an owner and agent example.
At checkpoints, these sessions use the existing episode restart path instead of restoring the harness in place:
the sidecar supervisor and its attempt-specific model configuration are not part of OpenCode's exported state.
MCP grants keep their configured routes and authorization independently of this model route.
