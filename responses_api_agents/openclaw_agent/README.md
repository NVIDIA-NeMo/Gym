# OpenClaw Agent

Runs OpenClaw CLI (`openclaw agent --local --json`).
OpenClaw runs its own tools internally.
Resources server is used for verifier.

Pinned release: OpenClaw 2026.11.5 on Node.js 24.22.3. Capability level: Observability; training capture, below,
is opt-in. The Terminal-Bench 2.1 preset `terminal_bench_2_1/openclaw` and the AnyTerminal OpenClaw preset keep
2026.6.11 so the exec tool works on task images with glibc 2.31 (see [EnvironmentServer sandbox sessions](#environmentserver-sandbox-sessions)).

Training token-ID capture is off by default. With `model_server`, model calls go to the Gym Model Server under
the rollout's prefix. Run-level `token_id_capture.enabled: true` and either the agent's `token_id_capture: true`
or run-level `token_id_capture.all_agents: true` route those calls through capture. Capture also needs a capture
store and a model backend that returns token IDs (see
[Training on External Agent Harnesses](https://docs.nvidia.com/nemo/gym/main/tutorials/training-tutorials/external-agent-harnesses)).
Token IDs and generation log probabilities reach the Gym capture store when the backend returns them. This was
checked for one single-turn call without tools. Multi-turn tool episodes can change sampled output before replay:
OpenClaw drops whitespace-only text and rewrites `bash` to `exec`. Capturing the original sample does not prove
that the returned transcript can select it for training. Exact returned-history selection can fail, and changed
model-visible history must not reuse the original token prefix.

Evaluation can use a bound model with `return_token_id_information: true` while Gym token capture is off.
OpenClaw returns the final answer and tool history, but its transcript does not export the inline generation
token IDs and log probabilities that NeMo-RL needs for training. Enable Gym token capture for training.

With fingerprint capture, an unmatched rewrite can mask the whole rollout for training. To train across such
rewrites with NeMo-RL, enable `token_capture.enabled` and `token_capture.forest.enabled`. RL configures Gym
to use `source_history`. The default `token_capture.forest.selection_policy: returned_history` can reject
rewritten output. In a local probe with `all_captured`, all four sampled calls became separate roots. That
policy can include usable discarded attempts. The probe used synthetic tokens and log probabilities.
Configs that call their own provider instead of `model_server`, such as `environments/openclaw_math`, do not capture.

For a completed reply, the adapter preserves the provider response ID of the retained final model message. The sandbox verifies the returned text and reasoning; the local CLI adapter verifies its text projection after a successful exit with an identified session transcript. A CLI-only mirror, changed fallback,
failed message, conflicting response ID, later user turn, or ambiguous transcript branch cannot declare that identity.
This lets capture distinguish separate roots that produce identical final text without changing OpenClaw's replay.
The provider runtime and actual tool execution remain unchanged.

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

To let the model see its earlier reasoning after a tool call, add
`--config responses_api_agents/openclaw_agent/configs/profiles/replay_reasoning.yaml` after your
OpenClaw and vLLM model configs. This preset keeps OpenClaw’s `thinking` set to `off` and uses the
reasoning effort configured on the model server. Sandbox sessions enable OpenClaw’s reasoning replay by
default. Set `model_compat.requiresReasoningContentOnAssistantMessages: false` to disable it explicitly.
If your model’s chat template discards historical reasoning, enable history in the template as well
(for example, `chat_template_kwargs.truncate_history_thinking: false` for templates supporting that option).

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
  results, so changing it can change rollouts. When unset, OpenClaw 2026.11.5 assumes 128,000 tokens for the
  generated entry (2026.6.11 assumed 200,000). If the model server has a smaller limit, long
  episodes can send requests the server rejects. Gym's
  `vllm_model` turns each rejection into an empty reply by default; OpenClaw does not see that as a
  context overflow, so it does not compact, and the run ends early.
- `max_output_tokens`: most output tokens OpenClaw requests per call for a generated model entry; it
  requests less when its estimate of the input leaves less room in `context_window`. When unset,
  OpenClaw 2026.11.5 requests half of `context_window`, at least 8,192 and at most 32,768 tokens (32,768 with
  the assumed window); 2026.6.11 requested 8,192.
- `model_compat`: flags merged into the generated model entry's `compat` block (OpenClaw's
  `models.providers.<id>.models[].compat`), for what the Gym model server's endpoint needs.
- `image_input`: declare image support in sandbox sessions without prompt images (default `false`);
  prompt images declare it automatically.
- `workspace_root`: where per-request workspaces are created and deleted
- `openclaw_agent_id`: passed to `--agent`
- `thinking`: passed to `--thinking` (off, low, medium, high, ...)
- `system_prompt`: prepended to the user message
- `setup_timeout`: seconds for `openclaw setup`
- `timeout`: seconds for the `openclaw agent` run
- `model_timeout_seconds`: request and stream-idle timeout for the generated Gym model provider
  (default: 600 seconds). OpenClaw still caps this by the overall agent deadline. Explicit provider
  `timeoutSeconds` settings in local-mode `openclaw_config` take precedence.
- `compaction_timeout_seconds`: OpenClaw's `agents.defaults.compaction.timeoutSeconds`, how long one context
  summarization call may run before OpenClaw cancels it. Unset by default: the key is then not written and
  OpenClaw's own default (180 seconds) applies. `model_timeout_seconds` does not cover these calls. An explicit
  setting in local-mode `openclaw_config` takes precedence.
- `extra_args`: extra flags appended to `openclaw agent`. Unless they choose the session themselves
  (`--session-id`, `--session-key` or `--to`), the adapter passes its own `--session-id`, which it uses to find
  a stopped run's history.
- `env`: extra env vars for the subprocess (e.g. provider API keys)
- `openclaw_config`: deep-merged into the generated `openclaw.json`
- `openclaw_version`: exact OpenClaw release or `"latest"`, resolved once at Gym startup.
  Wrapped agents accept the setting under `agent_kwargs`. The concrete version reaches the task installer.
  The host installer honors `OPENCLAW_VERSION` and falls back to `setup_openclaw.DEFAULT_OPENCLAW_VERSION`.
  An already-installed `openclaw` is only
  reused when `openclaw --version` reports exactly the resolved version; anything else
  is reinstalled on first local use after a restart. The `node` it would run must also satisfy the
  release's `engines.node` range, since 2026.11.5 prints its version on an unsupported Node but refuses to run.
  After an install, the launcher selected on `PATH` must report the requested version, or that local request fails.
  Gym reads the pinned release's per-agent SQLite transcripts with OpenClaw's SDK after the worker stops
  (`export_sessions.mjs`). If that export fails, the response keeps the CLI's final text without the tool calls.
  The export runs the SDK of the OpenClaw that `command` runs: a one-word `command` (the launcher, under `node` from
  `PATH`) or an interpreter followed by the entrypoint's path (`/opt/node/bin/node .../openclaw/openclaw.mjs`).
  A package runner such as `npx openclaw` chooses the package itself, so its responses keep only the final text.
  Older releases that write JSONL sessions remain readable.
- `subagents`: offer OpenClaw's sub-agent tools in sandbox sessions (default `false`; see [Sub-agents](#sub-agents))
- `node_bin_dir`: directory put before `PATH` when running `openclaw`. Setup uses the
  same order for its version probes and for `npm`, so a bundled runtime is checked
  as the rollout will use it.
- `OPENCLAW_NODE_VERSION` (env only): Node.js version fetched when `npm` is absent
  (default `24.22.3`, the newest release of the Node 24 LTS line OpenClaw supports).
  The build is picked for the host platform — Linux, macOS and Windows on x64 and
  arm64. Other platforms raise, since nodejs.org publishes no build for them;
  install Node.js yourself and put `npm` on `PATH`.

Runtime compatibility is validated before reuse: a system `npm` is only used when
its `node` satisfies the `engines.node` range of the requested OpenClaw release
(`setup_openclaw.OPENCLAW_ENGINES_NODE` for pinned releases, `npm view` for
others), and a cached local toolchain is only
reused when it reports exactly the requested Node version. Incompatible runtimes
are replaced, not bypassed silently.

Local CLI calls need the same glibc 2.33 or newer on the host for OpenClaw 2026.11.5's `exec` tool; on an older
glibc each `exec` call fails with "native child reaping is unavailable".

The host installer settings above apply only to local CLI calls, with installation deferred
until the first call rather than startup. Concurrent callers share one background-thread
attempt; it does not block the event loop, and failed installs can be retried.
Sandbox sessions use their separate in-sandbox installer and the exact
configured `openclaw_version`; host environment overrides do not change that runtime.
`sandbox_runtime_upload` prepares that runtime on the host instead; see
[Upload the runtime from the Agent Server host](#upload-the-runtime-from-the-agent-server-host).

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

OpenClaw bounds a context summarization call separately, with `agents.defaults.compaction.timeoutSeconds`
(180 seconds unless set). Gym hands OpenClaw a model reply only once it is complete, so a summarization
that takes longer is cancelled, whatever `model_timeout_seconds` is. Set `compaction_timeout_seconds`
to give these calls more time; the adapter then writes the key into the session's OpenClaw configuration.

The installer supports Linux glibc on x86_64/aarch64 and musl on x86_64. The task image needs no Python:
the supervisor and harness runner are Bash scripts. Session setup installs a missing Bash with apt-get or apk
when running as root; otherwise preinstall Bash. Existing tools are preserved. Node 24.22.3 and OpenClaw are installed under
`/tmp/nemo-gym-openclaw-node-24.22.3-<version>`. Node archives are checked against upstream SHA-256
sums; the installed package version is verified before caching and when reusing a cached runtime.
OpenClaw 2026.11.5 runs exec-tool commands through a compiled process helper whose glibc build needs glibc 2.33 or
newer (Debian 12, Ubuntu 22.04 or later); the musl build has no such floor. For an image with an older glibc, such
as Debian 11 or Ubuntu 20.04, both installers put Debian 12's glibc 2.36 beside the runtime and point OpenClaw's
Node.js alone at it with patchelf; both downloads are pinned by SHA-256. The image's own libraries, and the commands
the agent runs, stay as they are. The in-sandbox installer needs `dpkg-deb` to unpack that glibc; with
`sandbox_runtime_upload` the host prepares it and the sandbox needs nothing more; the host downloads it only for
a release that ships the helper, so a release without one (2026.6.11) is served from a warm host cache with no
network. Where the helper still does not
load, such as an image without `dpkg-deb` or a preinstalled `sandbox_runtime_dir`, session setup refuses the image
with HTTP 422 instead of letting every `exec` call fail.
The refusal's failure report carries a harness failure of kind `agent_runtime_unsupported` (stage `seed`, operation
`openclaw.setup`), so a reader of the failed rollout can tell this case from other refused seeds.
A version-scoped `flock` serializes runtime installation and cache validation across session setup
attempts. Missing `flock`, `curl`, CA certificates, `tar`, `gzip`, `sha256sum`, and `awk` are installed with `apt-get` or `apk` only when
running as root. Other images receive an actionable prerequisite error. Installation errors include
the failed command, exit status, provider error, stdout, and stderr. Supporting these architectures does not establish
validation on every task image; record the actual image digest and runtime versions with each run.

### Upload the runtime from the Agent Server host

The in-sandbox installer needs `curl`, a CA bundle, `tar`, `gzip`, `sha256sum`, `awk`, `flock` and network access to
nodejs.org and the npm registry inside the task sandbox, and it adds missing tools only as root, with `apt-get` or
`apk`. A task image that runs as a non-root user without `curl`, or a sandbox without network access, cannot install
the runtime. Set `sandbox_runtime_upload: true` for those:

```yaml
openclaw_agent:
  responses_api_agents:
    openclaw_agent:
      sandbox_runtime_upload: true
```

It is off by default, and the in-sandbox installer stays the default. With it on, installing needs only Bash,
`tar` and `gzip` in the sandbox, and a `/tmp` its user can write: no `curl`, no network, no root and no package
manager. Running is another matter: the image must hold the shared libraries the official Node.js build links to,
such as `libstdc++.so.6`, as it must for the in-sandbox installer. Setup cannot add them.

- **Host.** On the first seed for a sandbox platform, the Agent Server host downloads the pinned Node 24.22.3 build
  for that platform, the release the in-sandbox installer installs, and checks it against a SHA-256 pinned in
  `sandbox_runtime.py`. It then installs `openclaw@<openclaw_version>` with that build's own npm, the one the
  in-sandbox installer runs, so both resolve the same tree. A release whose `engines.node` range does not accept that
  Node is refused with a 422. Both archives are cached under `openclaw_sandbox_runtime` in Gym's `cache_dir` and
  reused by later seeds: about 245 MB per platform for 2026.11.5 and about 120 MB for 2026.6.11, which each seed
  uploads. The host needs HTTPS access to nodejs.org and to the npm registry until the cache is warm; a host without
  it can be given the archives in that directory. No npmrc file shapes the install. Of the host's `npm_config_*`
  environment variables, only those that say where packages come from apply (`registry`, `proxy`, `https_proxy`,
  `noproxy`, `cafile`, `strict_ssl`), along with proxy variables such as `HTTPS_PROXY`. Seeds of one worker share one
  download or build; each worker with a cold cache runs its own. A build is stopped after 30 minutes so that a stalled
  one does not hold later seeds; the next seed starts it again.
- **Sandbox.** Each seed uploads both archives, unpacks them in a private directory beside the runtime directory,
  runs the packages' install scripts with `npm rebuild --offline`, checks that the CLI runs and that the package
  declares `openclaw_version`, and renames the result to
  `/tmp/nemo-gym-openclaw-runtime-node-24.22.3-openclaw-<version>` in one step. A concurrent seed sees a whole
  runtime or none, and a runtime that is already there is kept without uploading anything. Setup then applies the
  same check as for `sandbox_runtime_dir`: the package version, its Node engine range, and that the exec tool's
  compiled process helper loads. The two settings cannot be combined.

The `openclaw` package tree is not portable across platforms. npm selects per-platform packages that hold prebuilt
binaries (in 2026.11.5, among others, `@openclaw/proc-safe-<os>-<cpu>-<libc>`, `@lydell/node-pty-<os>-<cpu>` and
`@esbuild/<os>-<cpu>`), and some packages have install scripts; `esbuild`'s checks its platform binary. The host
therefore installs with `--os linux`, `--cpu` and `--libc` set to the sandbox's platform, never to
its own, and with `--ignore-scripts`; the scripts run in the sandbox, on the platform they are for.

Platform limits:

- **Sandbox:** Linux with glibc 2.28 or newer, on x86_64/aarch64. Other platforms are refused at seed with a 422.
  That includes musl: the in-sandbox installer adds or privately replaces the C++ runtime its musl Node build needs,
  as root, and nothing is installed into the image here. Use the in-sandbox installer or `sandbox_runtime_dir` for
  a musl image. OpenClaw 2026.11.5's exec tool needs glibc 2.33 or newer, as with the other ways to install: on an
  older glibc the runtime is uploaded, the check after it finds that the process helper does not load, and the seed
  is refused with a 422. Pin 2026.6.11 for such images.
- **Host:** npm needs a Node.js that runs on the host. The sandbox's build is used where it runs, a glibc Linux host
  of the sandbox's architecture. Otherwise the pinned Node 24.22.3 build for the host is downloaded too, on macOS
  and glibc Linux, x86_64/arm64. So a macOS/arm64 host can prepare a Linux x86_64 runtime. On any other host, such
  as Windows or musl Linux, the seed fails with an error that names the cache directory to fill.
- **Packages:** the install scripts run in the sandbox whatever npm settings the task image carries: its
  `npm_config_*` variables and npmrc files do not apply to the rebuild. `--offline` keeps npm itself from fetching
  packages. It does not keep an install script from making network calls of its own; whether a script can download
  depends on the sandbox's network policy. No script of 2026.6.11 or 2026.11.5 compiles or downloads on the
  supported platforms.

The runner uses ordinary sandbox `exec`; no PTY/session API is required. Its internal deadline
leaves time for harness termination before the provider deadline. Session close requests a stop and
waits for a cleanup receipt before detaching. A disconnected HTTP waiter leaves the shared invocation running. A missing or failed receipt blocks verification.
For old musl images, a checksum-pinned C++ runtime is extracted privately and used only by the
private Node binary; task Node/Python and the global library search path are not replaced.

Per-session OpenClaw state/config, prompt, transcript, and supervisor output are isolated under
`/tmp/nemo-gym-openclaw-sessions/`. OpenClaw reads the generated config directly without onboarding
or creating bootstrap files in the task repository. Task HOME, XDG directories, PATH and
dependencies are preserved for tools and verification.
The generated config turns off OpenClaw's memory upkeep, which is on by default and is not part of the task:
the scheduled "dreaming" turn (`plugins.entries.memory-core.config.dreaming.enabled`), which starts a session of
its own at a fixed hour of the day, and the memory flush before a compaction
(`agents.defaults.compaction.memoryFlush.enabled`), which asks the model to write `memory/<date>.md` into the
workspace.
The sandbox adapter enables `read`, `write`, `edit`, `exec`, and `process`; channel and user-plugin
execution and required direct-HTTP tool grants are unsupported, and sub-agents are off unless `subagents: true`
(see [Sub-agents](#sub-agents)). MCP tool grants become streamable-HTTP
`mcp.servers` entries, and the model sees their tools as `<grant>__<tool>`: the adapter turns off OpenClaw's tool
search, which 2026.11.5 enables by default to hide them behind `tool_search`. `mcp_tool_timeout_seconds` sets
their per-request timeout, written as `requestTimeoutMs` (OpenClaw's default is 60 s). Before the agent runs, the
adapter connects to each grant with
`openclaw mcp probe <grant> --json`: a required grant that does not connect fails the activation, and an optional
one is left out and reported as an `mcp_server_skipped` gap. `probe --json` exits 0 when a connection fails on
2026.6.11 and 1 on 2026.11.5, so a grant counts as connected only when the probe exits 0 and its JSON lists the
grant under `servers` with no diagnostic for it.
A task's own MCP servers and skills directory reach OpenClaw too. In a borrowed task sandbox the adapter reads
the task context file a Harbor environment server writes (`/tmp/.nemo-gym/task.json`) at seed. Each MCP server the
task declares becomes an `mcp.servers` entry beside the grants (a URL over streamable HTTP, or over SSE when the task
says so; a `stdio` server is started by OpenClaw in the sandbox), and is probed like a required grant: a task server
that does not connect fails the activation before any model call. A server the environment server also grants
(Harbor's `task_mcp_grants`), under the same name and for the same streamable HTTP endpoint, is configured once: the
grant's entry, with its headers and timeout, and it must connect whether or not the grant is required. The task's
skills directory is loaded through
`skills.load.extraDirs`, and the session's skill allow list names the skills in it, so none of OpenClaw's bundled
skills reach the model. A declaration OpenClaw cannot be given (no name, no URL or command, the name of a grant
for another endpoint, a relative skills path, a skills directory that is missing from the sandbox or cannot be
listed) refuses the seed, and a context file or skill file the sandbox cannot read fails it.
Each probe runs under the same process supervisor as the agent, with its own directory and cleanup receipt, so a
probe that exceeds its 120-second limit is stopped inside the sandbox (some providers stop only their local client on
an exec timeout). The agent starts only after the probe's termination is confirmed, and session close stops a probe
that is still running before it releases the sandbox. A grant can pass the probe and still fail when the agent
starts; OpenClaw then logs `failed to start server "<grant>"` and runs on without its tools. The adapter reads that
from the run's stderr: a required grant fails the activation with HTTP 502, and an optional one is reported as an
`mcp_server_skipped` gap. A probe failure in a 502 or a gap names only the error kind, an HTTP status, a bootstrap
class (such as a missing executable) and the configured server's URL origin; the probe's own output, which can
echo server responses, stays in its files in the session directory. Either 502 carries a failure report that
selects a harness failure of kind `agent_route_failed` at stage `agent`, with the operation `openclaw.mcp_probe` for
a server that failed its probe and `openclaw.mcp_startup` for one that failed when the agent started; a failure of
the sandbox provider below a probe is linked as its cause. OpenClaw's internal `gateway`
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

OpenClaw 2026.11.5 drops whitespace-only assistant text before tool calls and executes and replays
the model's `bash` call as `exec`. The adapter preserves this behavior in subsequent model requests.
The model server's captured response retains the original sample; the harness transcript and later
captured requests describe what OpenClaw retained and replayed. These are separate evidence and must
not be treated as an unchanged token prefix or made equal by altering model requests. The pinned-CLI
regression checks the replayed tool calls, their command results, and the final provider response ID.

Sandbox request support is deliberately explicit:

- One activation per session. Concurrent sessions are independent.
  Identical activation requests join the running task or replay its result/error. A different request
  is rejected with HTTP 409. Session close owns cancellation; waiter cancellation does not stop the harness.
- EnvironmentServer assigns the session ID. Repeating the full seed request is idempotent, even
  without the original cookie; reusing its ID for different inputs is rejected. Close accepts the
  explicit ID and episode without a cookie, including after a lost seed response. Closing an
  unknown ID prevents a delayed seed from creating it. Filesystem paths use independent random IDs.
- One user prompt, optionally preceded by one system message. Text-part arrays are accepted. Sandbox sessions
  also accept base64 data-URI `input_image` parts, with or without text; local execution rejects images with HTTP 422.
  Each image occurrence gets a separate file under `<session>/home/.openclaw/media/`, removed on close, so repeated
  images remain repeated. The adapter appends each file's absolute path on its own line after the prompt text;
  OpenClaw attaches the images it names (2026.11.5 ignores the older `[Image: source: <path>]` marker).
  These session-specific paths remain visible to the model. Image order is preserved, but text/image interleaving
  and the requested `detail` are not. For image-capable sessions, the adapter disables OpenClaw's configurable
  1200 px resize. OpenClaw can still resize or re-encode large images in its own file-loading and
  byte-limit processing. Exported conversations retain images as data URIs. Completed and output-limit replies
  must retain every supplied image occurrence; wall-time limits keep their existing behavior.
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

A run that the model's context window ended returns an `incomplete` response with `model_context_limit` in
`ng_agent_outcome`, no error, and its partial output and usage. This covers a CLI precheck or provider refusal
reported as `context_overflow`, and a last model call that failed with "Context window exceeded". The Environment
Server verifies the partial work, as for a time limit, without retrying the episode. Cleanup failures still fail
the activation. When the whole-run deadline cuts a run whose last model call had failed at the context window, the
response is `incomplete` with `agent_timeout`: the deadline is the ending.

A reply cut at its output-token limit ends the run as `incomplete` with `model_output_limit`. OpenClaw 2026.11.5
exits 1 after such a reply when it holds only reasoning: it reports an incomplete turn or, when the reply took
longer than its session watchdog allows without progress (6 minutes), "Reply operation stalled". The cut reply is
in the transcript, so the adapter returns the same `incomplete` response and the Environment Server verifies the
work done so far. The same holds when the cut reply follows a tool call: OpenClaw asks the model once more for an
answer, the watchdog cancels that request, and the Gateway reports "session placement turn settlement is closed"
while the CLI's log names the cut reply ("incomplete turn detected" with `stopReason=length`).

A stall after a reply that completed ends the run as `incomplete` with `agent_limit`: the session watchdog, a limit
of the harness, stopped the turn while a call that is not the session's own was open, for example a slow summary of
the conversation. The Environment Server verifies the work done so far. OpenClaw starts such a summary in the middle
of a turn when its own check finds the context full, and first records a reply that holds only a "Context window
exceeded" error; a stall during that summary is the same ending, not a context limit and not a failure. A model call
that never answered leaves an aborted reply instead and still fails the activation, as does any other CLI error.

Sandbox sessions report these endings of OpenClaw 2026.11.5 with a cause:

| Ending | Reported cause |
| --- | --- |
| The model's context window is exceeded | `model_context_limit` |
| A connection error, a terminated request, or a model idle timeout | `model_transport_error` |
| A model response stream that opens and delivers no event before the first-event timeout | `model_transport_error` |
| OpenClaw stops the turn because the model repeated a tool call with invalid arguments, or to a tool that does not exist | `agent_invalid_output` |
| The model's reply holds a tool call OpenClaw cannot use (no such tool, or arguments that are not valid JSON), and asking again gives the same | `agent_invalid_output` |

A turn stopped on a call that kept failing inside its tool stays `unknown`, because the failure can be the tool's.
A run OpenClaw's session watchdog stops ("Reply operation stalled") is `incomplete` when its last recorded reply
completed or is the error of OpenClaw's context check (`agent_limit`), or was cut at its output-token limit
(`model_output_limit`), all described above. A stop that leaves an aborted reply or another failed reply stays a
failure with that reply's cause.

Usage sums observed assistant model calls, including cache reads/writes and failed final calls.
Transcript rewrites retaining the same response ID and message count once; synthetic CLI summary
messages carrying cumulative usage do not count again or override the model's terminal status.
Conflicting messages with the same response ID are excluded with an accounting gap. Records without
response IDs count separately with an identity gap, since their duplication cannot be established.
Auxiliary model calls, such as compaction, are absent from the transcript. A coverage gap is always
reported because interrupted compaction need not leave an event. Totals therefore need not equal
all backend calls. Missing per-call usage and
unavailable reasoning-token details are also reported as observation gaps; the full branch history is retained.
Reasoning tokens are reported only when every counted call carries a count. The CLI envelope's total is never used
for them, because it counts a call without one as zero.
An explicit wall, model-output or context-window limit returns partial output as `incomplete`.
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
`sandbox_runtime_upload: true`, or
`sandbox_runtime_dir` to an absolute sandbox path that holds `node/` and `openclaw/` as the installer lays them out.
Build it into the image with `bash install_openclaw_runtime.sh <dir> <openclaw_version>`; the image also needs `bash`,
since the session prepare step would otherwise run `apk` or `apt-get`, which the policy blocks. Instead of installing,
setup checks that the runtime's Node satisfies the installed package's engine range, that the CLI runs, that the exec
tool's compiled process helper loads, and that the package declares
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
`sandbox_runtime_dir`. To upload the runtime instead, set `sandbox_runtime_upload: true` and
`sandbox_runtime_dir: null` under the profile's own instance name: the profile requires a value for
`sandbox_runtime_dir`, and the two cannot both be set.

HLE, HLE Diamond, GPQA and APEX Shortlist need no Environment Server setting: their judges serve no tools, so their
Environment Servers grant the agent none. This agent rejects a required `direct_http` grant with a 422, so a
benchmark whose Resources server serves its tools over direct HTTP does not pair with it.

### Sub-agents

`subagents: true` offers OpenClaw's sub-agent tools (`sessions_spawn`, `sessions_yield`, `subagents`) in sandbox
sessions. It is off by default, and a session without it runs exactly as before. Turn it on in the agent's config or
with an override such as `++openclaw_agent.responses_api_agents.openclaw_agent.subagents=true`. It needs
`openclaw_version` 2026.11.5 or later; an older version refuses the seed with a 422.

`openclaw agent --local` cannot run sub-agents: `sessions_spawn` fails with `published reply runtime missing`.
So with `subagents: true` each activation runs `run_gateway_turn.mjs` under the same process supervisor instead.
The script starts an OpenClaw Gateway in the sandbox on a free loopback port with a token it generates, sends the
turn with `openclaw agent --json`, and stops the Gateway before it exits. A sub-agent's result reaches the session
that started it as a later turn of that session, after `openclaw agent` has returned. The script therefore waits
until the Gateway reports no active work (`gateway.suspend.prepare` answers `ready`) and only then stops it. A
background `exec` command that is still running, such as a server the agent started, does not hold the turn open:
once it is the only work the Gateway reports and no write is pending, the turn ends and the command stops with the
Gateway, as it stops with `openclaw agent --local`.

For a turn that started sub-agents or yielded to wait for one, one answer without active work does not end the
turn: when a sub-agent reaches the run timeout its `sessions_spawn` call set, OpenClaw can report no active work
for 5 seconds before it tells the session that started the sub-agent. The script asks again 8 seconds later and
ends the turn when the Gateway still reports no active work, so such a turn takes 8 seconds longer. A `ready`
answer stops the Gateway from admitting new work, so the script reopens admission with `gateway.suspend.resume`
after each one that does not end the turn.

The wait ends with a failed turn, exit status 1 and the reason on stderr, when 10 polls in a row fail; a `busy`
answer starts that count again. Such a turn is a failed run, not one that reached its deadline.

A sub-agent runs on the configured model only, through a provider entry of its own (`nemo-subagents`, set as
`agents.defaults.subagents.model`). `sessions_spawn` takes a `model` argument, so the session's
`agents.defaults.modelPolicy.allow` lists that model under both provider entries and OpenClaw refuses a spawn that
names another.

What the adapter reports:

- **Output:** the root session's transcript, so the final message is the reply the root session wrote after its
  sub-agents' results arrived.
- **Usage:** the model calls of the root session and of every sub-agent. The sub-agents' provider entry sends
  `x-session-id` as the root session's ID followed by `-subagents`, so model call capture counts their calls and
  tells them from the root session's.
- **Observations:** one invocation per session. A sub-agent's invocation names its parent and the `sessions_spawn`
  call that started it, when its parent's transcript holds that call's accepted result, and owns the model calls
  its transcript names. Its status is what the stop reason of its last model call says: `completed` for `stop`,
  `incomplete` for `length`, `failed` for `error`, and `unknown` otherwise. A call of the root session that no
  transcript names, such as a rejected attempt, stays with the root invocation. A sub-agent's call that no
  transcript names belongs to one more invocation, whose ID is the sub-agents' `x-session-id` and whose parent is
  the root: OpenClaw closes a sub-agent's model call when it stops the sub-agent (a `runTimeoutSeconds` that
  elapsed, or `subagents` with `action: "cancel"`), and removes the session of a sub-agent spawned with
  `cleanup: "delete"`. A `sessions_spawn` whose `model` names the root's provider entry sends that sub-agent's
  calls with the root session's ID. A sub-agent spawned with `context="fork"` starts its
  transcript with a copy of its parent's entries, which the transcript header's `inheritedThrough` field
  identifies. It keeps them in its conversation; the model calls, tool executions and context compactions they
  name stay with the session that made them, and their usage is counted once.
- **Failures:** each `failed` sub-agent is one observed failure in the activation reply's failure report: a
  harness failure of kind `agent_run_error` at stage `agent`, with the operation `openclaw.subagent` and the
  sub-agent's invocation ID as its `operation_id`. The report selects no failure, so the root session's response
  is unchanged.
- **Collection:** one export of the session tree: the session index, the root's transcript and the transcripts of
  up to 64 other sessions. It fails as the export of a session without sub-agents does: without a transcript the
  run has no terminal assistant result and the request fails. A session the index lists without a transcript,
  such as one past that limit, keeps an invocation with an `agent_transcript_unavailable` gap, and a session
  that OpenClaw removed from its store (`cleanup="delete"`) is not reported.
- **Deadline:** the supervisor's time limit covers the Gateway, the turn and every sub-agent. A run that reaches it
  is stopped and reported as a timed-out run is without sub-agents: `incomplete`, with the transcripts written so
  far. A sub-agent still running at the deadline is stopped with the Gateway and its result is lost.

Costs and differences, measured with 2026.11.5 in a Linux arm64 container:

- The Gateway and its helper processes use about 2.5 GB of resident memory at their peak, against about 1 GB for
  `openclaw agent --local`. Give the sandbox that much memory.
- An activation takes 2 to 3 seconds longer.
- The Gateway adds a `Conversation info` block with a `sender` name to the prompt the model sees, and the
  descriptions of the sub-agent tools to every request.
- MCP grants, task MCP servers and task skills work as without sub-agents, in the root session and in sub-agents.
  The Gateway writes the `failed to start server` line the adapter reads to the same stderr file.

## Conformance checks

Run adapter tests in their own environment, including compatibility `/run`, concurrent signed-cookie
isolation, borrowed-sandbox ownership, timeout/cancellation cleanup, close replay, and rollout/token
capture routing:

```bash
gym env test +entrypoint=responses_api_agents/openclaw_agent +should_validate_data=true
```

On Linux, run the pinned CLI against the scripted conformance scenarios:

```bash
python -m scripts.harness_conformance.ci install --harness openclaw
python -m scripts.run_harness_conformance --harness openclaw --output results/openclaw-conformance
```

Use a fresh output directory. Session setup installs OpenClaw 2026.11.5 and Node 24.22.3 in
its local sandbox; no model credentials or host OpenClaw installation are required.
The registry also selects OpenClaw in the shared conformance CI matrix.
See the [runner guide](../../scripts/harness_conformance/README.md) for reports and rerun flags.
These probes use an agent-owned local sandbox and retained-output verification; borrowed sandbox
and real process cleanup are covered separately by the adapter tests. To enable the optional
real CLI termination test after the probe installer has run:

```bash
export GYM_TEST_OPENCLAW_ENTRYPOINT=/tmp/nemo-gym-openclaw-node-24.22.3-2026.11.5/openclaw/node_modules/openclaw/openclaw.mjs
export GYM_TEST_OPENCLAW_NODE=/tmp/nemo-gym-openclaw-node-24.22.3-2026.11.5/node/bin/node
gym env test +entrypoint=responses_api_agents/openclaw_agent +should_validate_data=true
```

A passing token-capture routing test proves the generated URL includes the capture route;
it does not establish training token-ID/logprob fidelity. Validate each real model/sandbox
pairing separately and inspect its agent response, verifier result, health, and cleanup evidence.
