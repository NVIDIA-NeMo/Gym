# Claude Code Agent

Runs Claude Code CLI (`claude -p`) as a NeMo Gym agent server.

Docs: [Anthropic Messages](https://docs.nvidia.com/nemo/gym/main/model-server/anthropic-messages) — how every Gym model server exposes `/v1/messages`, and how to wire this agent to any `model_server`.

## Quick start

### env.yaml

For Anthropic API:

```yaml
anthropic_api_key: sk-ant-...
anthropic_model_name: claude-sonnet-4-6
anthropic_base_url: null
```

For a local vLLM or Ollama endpoint that serves the Anthropic Messages API:

```yaml
anthropic_api_key: EMPTY
anthropic_model_name: Qwen/Qwen3-4B-Instruct-2507
anthropic_base_url: http://localhost:8000
```

`anthropic_base_url` should not include `/v1`. Claude Code appends `/v1/messages` itself.

### Launch

For a quick eval against Anthropic's API (or any endpoint set via `anthropic_base_url`), pass the resources server config, which includes the agent server config:

```bash
gym env start --resources-server reasoning_gym/reasoning_gym_claude_code_agent
```

#### Against a Gym model server

Every Gym model server now exposes `POST /v1/messages` (a default Messages ↔ Responses mapping on `SimpleResponsesAPIModel`), so Claude Code can run against any backend Gym serves — vLLM, OpenAI, an inference provider. Set the agent's `model_server` ref to that server (it takes precedence over `anthropic_base_url`); the harness resolves `ANTHROPIC_BASE_URL` to it and the CLI appends `/v1/messages`.

`reasoning_gym_claude_code_agent_model_server.yaml` wires the agent's `model_server` ref to `policy_model`. Compose it with any model server (here a vLLM serving `policy_model`):

```bash
gym env start \
  --resources-server reasoning_gym/reasoning_gym_claude_code_agent_model_server \
  --model-type vllm_model
```

This path needs only the model server's `policy_base_url`, `policy_api_key`, and `policy_model_name` (in `env.yaml` or as `+` overrides) — no `anthropic_*` vars.

Use `vllm_model` for OpenAI-compatible **chat** endpoints (vLLM, NVIDIA build, most providers) — it forwards to `/chat/completions`. `openai_model` forwards to the OpenAI **Responses** API (`/responses`), which only OpenAI/Azure implement, so it 404s against chat-only providers.

### Run the agent

```bash
gym eval run --no-serve \
    --agent reasoning_gym_claude_code_agent \
    --input resources_servers/reasoning_gym/data/example.jsonl \
    --output claude_code_rollout.jsonl \
    --limit 1
```

For the model-server config above, use `--agent reasoning_gym_claude_code_agent_model_server`.

### Smoke test

Check the `/v1/messages` proxy and the real-CLI seam without a full rollout. Launch a model server, then take its URL from the `gym env start` log (`'url': 'http://127.0.0.1:<port>'`):

```bash
gym env start --model-type vllm_model \
  +policy_base_url=https://integrate.api.nvidia.com/v1 \
  '+policy_api_key=${oc.env:NVIDIA_API_KEY}' +policy_model_name=meta/llama-3.1-8b-instruct

# 1. proxy speaks Anthropic Messages (add "stream": true for the SSE path):
curl $URL/v1/messages -H 'content-type: application/json' \
  -d '{"model":"x","max_tokens":64,"messages":[{"role":"user","content":"2+2?"}]}'

# 2. the real Claude Code CLI runs against it:
ANTHROPIC_BASE_URL=$URL ANTHROPIC_AUTH_TOKEN=local \
  claude -p --output-format stream-json --max-turns 2 --model meta/llama-3.1-8b-instruct -- "What is 2+2?"
```

## Description

The agent runs `claude -p` as an async subprocess for each request. Claude Code handles all tool execution (Bash, file read/write) internally. The agent parses the stream-json output into NeMoGym output items and forwards the response to a resources server for verification.

Claude Code talks to the model via the Anthropic Messages API (`/v1/messages`). This means it can connect to Anthropic's API directly, to any local endpoint that implements `/v1/messages` (vLLM, Ollama), or — via the agent's `model_server` ref — to any NeMo Gym model server, since every Gym model server now serves `/v1/messages` by mapping Messages ↔ Responses around its own `responses()` backend.

By default the agent runs with `--bare`, which skips auto-discovery of hooks, skills, plugins, MCP servers, memory, and CLAUDE.md so each scripted call starts clean and fast; Claude still has access to Bash, file read, and file edit tools. This isolation is the default because it keeps evals reproducible — a rollout depends only on the model, the task input, and the explicit config, not on ambient state of the host. This is the recommended mode for scripted and SDK calls per [Claude docs](https://code.claude.com/docs/en/headless#start-faster-with-bare-mode). The runtime is configurable via `bare`, `mcp_config`, and `settings` (see [Runtime capabilities](#runtime-capabilities)).

For local execution, Claude Code is auto-installed on the first local invocation
via npm or a local Node.js binary if not already on PATH.

## Configuration

```yaml
claude_code_agent:
  responses_api_agents:
    claude_code_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: my_verifier
      concurrency: 32
      model: claude-sonnet-4-6
      anthropic_api_key: ${oc.select:anthropic_api_key,""}
      anthropic_base_url: null
      max_turns: 30
      timeout: 300
      system_prompt: null
      allowed_tools: null
      disallowed_tools: null
      claude_code_version: "2.1.312"
      thinking: null
      max_thinking_tokens: null
      fold_thinking: null
      bare: true
      mcp_config: null
      settings: null
```

- `concurrency`: max simultaneous `run()` calls
- `model`: model name. Full names like `Qwen/Qwen3-4B-Instruct-2507` are kept as-is for local endpoints; the provider prefix is stripped only when `anthropic_base_url` is not set
- `anthropic_api_key`: unused with `model_server`. Otherwise the Anthropic API key, or the token your `anthropic_base_url` endpoint requires (leave empty for an endpoint without auth). Read from the top-level `anthropic_api_key` when set, otherwise empty. With neither `model_server` nor `anthropic_base_url` the CLI calls the Anthropic API directly, so an empty key is refused at seed and on `/run`
- `anthropic_base_url`: if set, used as `ANTHROPIC_BASE_URL`. Leave null for the real Anthropic API
- `max_turns`: passed to `--max-turns`. Set to `null` to omit the flag entirely (unlimited turns)
- `timeout`: per-request wall-clock seconds. On timeout the CLI is killed and the transcript streamed so far is returned
- `system_prompt`: appended to Claude Code's built-in system prompt via `--append-system-prompt`. The data's system message (if any) is also appended after this.
- `allowed_tools`: passed to `--allowedTools` (e.g. `"Bash,Read"`)
- `disallowed_tools`: passed to `--disallowedTools`
- `claude_code_version`: Claude Code version. Sandbox sessions require it and download this exact native release; the shipped config pins the tested version, 2.1.312. Locally it pins the npm auto-install, which runs only when no `claude` is on PATH (`null` installs the latest)
- `thinking`: passed to `--thinking` (`disabled`, `adaptive`, or `enabled`)
- `max_thinking_tokens`: passed to `--max-thinking-tokens` to cap thinking token usage
- `fold_thinking`: whether thinking is folded into the assistant message text as `<think>...</think>`. `null` (default) folds it unless training-token capture is on. `false` returns the capture-style transcript without capture: thinking as separate `reasoning` items, so the final message holds only the answer (useful when a judge grades the final message). `true` is rejected under capture
- `bare`: when `true` (default), pass `--bare` to skip auto-discovery of hooks, skills, plugins, MCP servers, memory, and CLAUDE.md. Set to `false` to let Claude Code discover those from `CLAUDE_CONFIG_DIR` and the working directory
- `mcp_config`: path to an MCP server config file, passed to `--mcp-config`. Explicit, so it works regardless of `bare`
- `settings`: path to a settings JSON layered into the per-run `CLAUDE_CONFIG_DIR/settings.json`. Top-level keys override the defaults; the `env` block is shallow-merged so telemetry stays disabled unless you override it

For the full set of Claude Code CLI flags see the [CLI reference](https://code.claude.com/docs/en/cli-reference).

## Runtime capabilities

The agent defaults to a plain `bare` CLI call for simplicity and reproducibility. Use the `bare`, `mcp_config`, and `settings` knobs (documented above) to opt into other common setups:

- **Skip auto-discovery (default):** `bare: true`, `mcp_config: null`, `settings: null`.
- **Enable auto-discovery:** set `bare: false`. Claude Code then auto-discovers from `CLAUDE_CONFIG_DIR` and the working directory.
- **Add MCP servers:** set `mcp_config` to a config file path. `--mcp-config` is explicit, so it applies even with `bare: true`.
- **Layer custom settings:** set `settings` to a JSON file path. It is merged into the per-run `CLAUDE_CONFIG_DIR/settings.json` (env shallow-merged onto the telemetry-disabling defaults).

The per-run `CLAUDE_CONFIG_DIR` is created fresh for each request and removed afterward, so opted-in content is staged per rollout and does not leak between runs. This is the staging seam reused by skills evaluation (placing skills under `CLAUDE_CONFIG_DIR/skills/`).

## Skills evaluation

Skills are evaluated as a run-level variable, not a dataset field — the same skill-agnostic dataset is reused across skill variants (mirroring how `prompt_config` works). You point `skills.path` at a directory of [Agent Skills standard](https://agentskills.io/specification) skill directories on `gym eval run`, and the agent stages them into each request's `CLAUDE_CONFIG_DIR/skills/` so Claude Code's native discovery picks them up. When skills are present, `--bare` is forced off for that request regardless of the `bare` config.

Expected layout (each skill is a directory with a `SKILL.md`):

```
skills/variant_a/
├── cot_enhanced/
│   └── SKILL.md
├── tool_focused/
│   ├── SKILL.md
│   └── references/
│       └── api_spec.md
└── baseline/
    └── SKILL.md
```

Compare two variants over the same dataset by changing only `skills.path`:

```bash
gym eval run --agent reasoning_gym_claude_code_agent \
    --input resources_servers/reasoning_gym/data/example.jsonl \
    --output rollouts_variant_a.jsonl \
    +skills.path=skills/variant_a/

gym eval run --agent reasoning_gym_claude_code_agent \
    --input resources_servers/reasoning_gym/data/example.jsonl \
    --output rollouts_variant_b.jsonl \
    +skills.path=skills/variant_b/
```

Each rollout result is stamped with a `skills_ref` for provenance and grouping during reward profiling:

```json
{
  "reward": 1.0,
  "skills_ref": {
    "path": "skills/variant_a/",
    "hash": "a1b2c3…",
    "skills": [{"name": "cot_enhanced", "description": "..."}]
  }
}
```

`hash` is a content digest of the skill directory, so optimizer loops (e.g. ACE, GEPA, EvoSkill) that mutate a skill **in place** at the same path still produce distinguishable variants. For concurrent candidate evaluation, give each candidate its own directory (`skills/cand-0/`, `skills/cand-1/`, …) to avoid a path-reuse read/write race.

The skills path is resolved like `input_jsonl_fpath` (relative paths check the working directory, then the Gym root). For distributed runs the directory must be on storage accessible to the agent process.

## Limitations

- With `model_server`, model calls go through Gym and can be captured. Direct Anthropic or
  `anthropic_base_url` runs bypass Gym capture.
- Enable training-token capture with run-level `token_id_capture.enabled: true` and either the
  agent's `token_id_capture: true` or run-level `token_id_capture.all_agents: true`.
- With training-token capture on, thinking is returned as separate `reasoning` items instead of
  `<think>` text. The response `id` is the last non-empty served model response id from the main
  conversation; subagent frames are excluded from this transcript. Pending tool calls remain as
  `function_call` items with `status="incomplete"` when the CLI times out. These witnesses let Gym
  attribute the parent transcript without assigning its reward to a subagent's captured chain.
  The served id is not a declared terminal id on `/run`; capture still corroborates it against the
  transcript. Without capture, thinking stays folded and unmatched tool calls remain omitted, unless
  `fold_thinking: false` selects the capture-style transcript.
- `turns_used` counts assistant messages, not tool calls.
- Token usage covers every model call the CLI made, its subagents' included. Input counts the
  prompt cache's reads and writes, and `cached_tokens` is the cache reads, or null when no cache
  count was reported; `reasoning_tokens` is null, since Anthropic reports none. A run that ends on
  its own takes it from the result event's `modelUsage` (its `usage` covers the main conversation
  only). A run cut off at the timeout has no result event; it counts each call once by message id,
  from Claude Code's session transcripts and its stream: a call that finished counts its final
  usage, and a call cut off in flight counts the input it was sent with but no output, which is
  reported only when a call ends. A call cut off before Claude Code recorded it, seconds after it
  started, is in neither and is not counted. Context compaction is missing, since Claude Code leaves
  it out of its transcripts (each compaction is one call over the whole context, about 0.5% of a
  long run's input).
- With model-call capture, a sandbox activation and the agent's own `/run` take their usage from the
  captured calls that their observations name. These are the calls of the assistant records and the
  summary calls of the compactions: the call whose answer is the persisted summary, and the requests
  for a summary whose answers Claude Code did not use. A run cut off at the timeout then counts its
  compactions too. The usage stays Claude Code's own count, and the observations hold the gap
  `model_usage_reconciliation_unavailable`, in five cases. A completed compaction has no captured
  summary call. A call that an invocation names is not captured exactly once. The capture holds a
  request for a summary that used tokens, that no invocation names and that states the session of
  one of the activation's invocations, or no session. The invocations name no call. A named call
  lacks a token count. A request for a summary is taken to have used tokens where the model server
  began an answer with a successful status, also where the answer was not completed: a stream that
  ended without its last event, raised or was cancelled, whatever token counts the capture holds for
  it. The exception is an answer whose record states the `response_source` `local`: the model server
  wrote that answer itself. By default, `vllm_model` writes such an answer where its backend refuses
  a request for its length. A request that got an HTTP error does not leave the usage unreconciled
  either. The agent names no request for a summary that was not answered. It names
  one whose answer Claude Code did not use only where the run has one invocation, that invocation
  has a compaction, and the request states the invocation's session in `metadata.user_id`. The
  requests of Claude Code 2.1.312 state it there. So the third case arises with a request that was
  not answered and that used tokens. It arises with a request that states such a session in a run
  with several invocations, such as a run with a subagent, and in a run that states no compaction.
  It also arises with a request that states no session, which can be a request of this activation or
  of another one, because the capture of a rollout holds the calls of every activation. A request
  that states the session of another activation does not leave the usage unreconciled.
- Through a Gym model server, the Anthropic Messages responses carry the cache reads in
  `cache_read_input_tokens`, so Claude Code counts them as against an Anthropic endpoint.
- Without model-call capture, and in a run whose usage stays unreconciled, usage is Claude Code's
  own count. Against vLLM it counts a call's prompt twice when the call's
  final usage reports no uncached input: Claude Code then keeps the prompt total it was sent when
  the call started and adds the cache reads and writes to it. With DeepSeek V4.1 Flash that is
  about 1 call in 135, or 0.7% extra input.
- Runs set `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`, so Bash has no `run_in_background` option and every
  command runs in the foreground under the Bash tool's timeout. The CLI waits for background tasks before it
  exits, so a backgrounded command would hold the run open after the final answer.

## Sandbox execution

The same `claude_code_agent` supports standard agent sessions. An EnvironmentServer
seeds `/v1/agent_sessions`, sends one text activation to the rollout-scoped
`/v1/responses`, and closes `/v1/agent_sessions/close` to collect observations.
Retries of the same activation reuse its result; a different activation requires a
new session. Unseeded requests retain the existing local behavior.

For an agent-owned sandbox, add these fields to the agent config:

```yaml
claude_code_version: "2.1.312"
sandbox_provider: sandbox  # top-level provider config, shared with other harnesses
sandbox_config:
  image: ubuntu:24.04
  workdir: /app
sandbox_install_timeout_seconds: 600
session_close_timeout_seconds: 60
```

The image must include coreutils, `gzip`, `tar`, and the libraries the Claude binary
requires; it needs no Python. Seed installs a missing `bash` on a root image with `apk` or
`apt-get`, and otherwise fails with a message that names it. Seed probes the sandbox's architecture and libc, downloads
and caches the matching Linux x64/arm64 release on the **Gym host**, then compresses
and uploads it in bounded pieces through the sandbox provider's file transfer API.
The sandbox needs no internet access for runtime setup. The Gym host needs HTTPS
access to the release service, or a supplied local binary as described below.

The sandbox installer decompresses the transfer, verifies the native bytes, and
atomically installs them in `/tmp/nemo-gym-claude-runtime-<version>`, separate from
session state. A file lock serializes installation. Later seeds in the **same
sandbox** verify the cached checksum and version before skipping the binary
upload; a fresh sandbox still needs the transfer. Closing a borrowed session
removes its private state and retains the shared runtime for subsequent sessions.

Host downloads use the current user's owned, mode-0700
`~/.cache/nemo_gym/claude` directory and are checked against the release manifest's
SHA-256. Verified file identities are memoized in each worker; edits or replacements
trigger verification again. Transfers stream from the compressed cache with at
most four 1 MiB pieces staged or uploading per worker, shared across sessions.
For an independently trusted checksum, set
`sandbox_executable_sha256`. An offline Gym host can supply
`sandbox_local_executable_path` pointing to a matching Linux binary on the host;
alternatively, `sandbox_executable_path` names a binary already **inside the
sandbox**. These two options are mutually exclusive and require
`sandbox_executable_sha256`.

`network_access: model_only` limits an agent-owned sandbox's egress to the model
endpoint's host. The CLI is uploaded from the Agent Server, so setup needs no other
host. `model_and_tools` also allows the host of each MCP tool grant; `model_only`
blocks those hosts, so it refuses a seed with a required `http` or `sse` MCP grant (a `stdio` server runs in the
sandbox and needs no host). The OpenSandbox
policy is set when the sandbox is created, so a session that borrows a task sandbox
rejects any value other than `inherit` (the default, the provider's network). Only
the OpenSandbox provider enforces the policy, so every other provider rejects a
restricted value, including ones with network controls of their own.
`network_access` cannot be combined with
`sandbox_config.provider_options.network_policy`. Each of these refusals fails the
seed with HTTP 422.
Under `model_only` the image must already include `bash`: the step that installs a
missing one on a root image runs after the sandbox starts, when the package mirrors
are out of reach. A borrowed sandbox relies on its owner's network policy. The policy
is only as strong as the OpenSandbox server's egress mode: in `dns` mode only name
resolution is filtered, so a hard-coded IP bypasses it; `dns+nft` also enforces it at
the IP layer and is needed for full isolation.

With neither `model_server` nor `anthropic_base_url` set, the CLI calls Anthropic's
API directly, so `model_only` allows `api.anthropic.com`, and the real API key is in
the sandbox. This path has not been run live behind the deny policy. It stops fetches
by host name, but that host also serves Anthropic's server-side web search, so the
policy alone may not stop the model from searching: pair it with
`disallowed_tools: WebSearch,WebFetch`. With a Gym model server, the sandbox holds
only placeholder credentials and this does not arise; the benchmark profile uses one.

Configure `model_server` as above, or `anthropic_base_url` and `anthropic_api_key`;
the endpoint must be reachable from the sandbox. With `model_server`, only
placeholder Anthropic credentials enter the sandbox; the configured direct
Anthropic credential stays on the host. `resources_server` is needed only
for the legacy agent `/run` path. Sandbox-only servers install no host CLI. For
local execution, installation happens on the first local invocation; concurrent
calls share setup, failures propagate, and a later call can retry.

The default YAML selects composition with an Environment Server rather than acting as an unbound
legacy swap source. To use `--resources-server X --agent-type claude_code_agent`
with legacy swap configurations, explicitly restore
`resources_server: {type: resources_servers, name: "???"}` on the agent. Existing
resource-bound recipes retain their bindings.

For borrowed execution, the seed request supplies `sandbox_access` with a direct
provider connection descriptor and an absolute task `workdir`. Resources prepares
the task directory; Claude Code only stages its own runtime and settings outside
it. Sessions take MCP tool grants, as described in [MCP tool grants](#mcp-tool-grants).
Optional static `mcp_config` and `settings` JSON files are staged
from the agent server, with the same command options as local execution. A
`skills.path` in the merged server config is copied into the session's
`CLAUDE_CONFIG_DIR/skills`, including supporting files; skills disable `--bare`
through the same command builder used locally. This fallback is sandbox-only:
local `/run` uses only its explicit `skills_ref`, and unseeded `/v1/responses` does
not pick up configured skills. The collector's
run-level skills option remains unsupported for materialized task rows.
`SandboxAccess.env` is forwarded to Claude Code, except the variables that the
agent sets itself and `PWD`, which stays the task workdir. A forwarded entry
replaces a variable of the same name of the sandbox. The seed is rejected with
HTTP 422, before the agent connects to the sandbox, when an entry's name begins
with `ANTHROPIC_`, `CLAUDE_CODE_` or `NEMO_GYM_` or is not a shell variable
name, or when its value holds a NUL character: see
[Check the environment variables of a borrowed sandbox](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#check-the-environment-variables-of-a-borrowed-sandbox).
Client settings belong in `extra_env`.

A Harbor task that declares `skills_dir` is taken, and the seed response declares `supports_task_skills`. At seed, for
a borrowed task sandbox, the adapter reads `skills_dir` from `/tmp/.nemo-gym/task.json` inside the sandbox and copies
that folder to the session's `CLAUDE_CONFIG_DIR/skills`, so Claude Code finds the skills through its own skill
mechanism; the activation then runs without `--bare`, as it does for `skills.path`. A task that declares no
`skills_dir` keeps `--bare`, so a with-skill run and a no-skill run of one benchmark differ in more than the skills
unless you set `bare: false` for both. The server makes a relative `skills_dir` absolute; a `skills_dir` only a shell
resolves (starting with `~` or containing `$`) or one that is not a folder in the sandbox fails the seed with a
terminal message. The task's MCP servers reach the session as tool grants (see below).

### MCP tool grants

A session takes the `mcp` tool grants in its seed request's `tool_accesses`, required and optional, over every
transport: such as the Resources Server's `/mcp` endpoint with `resources_tool_transports: [mcp]`, or the MCP servers
of a Harbor task that the `harbor` Environment Server grants. Each grant becomes a server under the grant's name in
the session's `mcp.json`, next to the servers of the static `mcp_config`:

| Grant transport | `mcp.json` entry |
| --- | --- |
| `streamable_http` | `{"type": "http", "url": ..., "headers": ...}`, the headers carrying the session's tool token. |
| `sse` | `{"type": "sse", "url": ..., "headers": ...}`. |
| `stdio` | `{"type": "stdio", "command": ..., "args": [...], "env": {...}}`. Claude Code starts the command inside the sandbox, as the user it runs as, and stops it when it exits. |

The CLI gets that file with `--mcp-config`, which applies with `--bare` too, and the model sees each grant's tools as
`mcp__<grant>__<tool>`. The file lives in the session directory, where the model can read it; a grant gives access
to its own episode's tools only.

The seed refuses with HTTP 422:

- a required grant of another kind, such as `direct_http`, which Claude Code cannot use; an optional one is
  left out;
- a grant whose tool names would collide with another grant's or a static `mcp_config` server's. Claude Code
  replaces each character other than a letter, digit, `_` or `-` in a server name with `_`, so `my.server` and
  `my_server` would share their tool names, and one server's tools would hide the other's;
- a required grant under `network_access: model_only`.

Claude Code has no setting that makes an MCP server required: in print mode it tries each configured server,
writes its stream-json `init` event with each server's status, then sends its first model request with the tools
of the servers that connected. A server still connecting is `pending` and its tools are missing. How long the CLI
waits depends on its version: 2.1.292 waits up to `MCP_TIMEOUT` (30 seconds by default), while 2.1.108 waits
about 5 seconds and has no setting to wait longer. A required server that takes longer to connect than the
session's CLI version waits fails the activation as described below, which real runs confirmed on both versions.
When a session has required grants, the CLI therefore runs under `require_mcp_servers.sh`, which reads the `init` event as it is written and stops the CLI when a required server's
status is not `connected`, so the run ends at its first model request. After the run, the agent server checks the `init` event
itself: a required grant that it does not list as `connected`, or a run without an `init` event, fails the
activation with HTTP 502 and an `agent_startup_failed` gap that names the servers and their status, so the turn is
never graded. This holds when the run then timed out, too: only a run that timed out before the `init` event, or
that failed for another reason, keeps that cause. An optional grant that did not connect is left out of the tools
and recorded as an `mcp_server_skipped` gap. The `harbor` Environment Server grants a task's MCP servers as
required, so a Harbor task's server that does not connect fails the turn. A server lost later in the run shows up as
failed tool calls. The connection check needs no tool in the image besides `bash` and `sleep`, which it finds on the
sandbox's `PATH`: when `extra_env` sets `PATH`, the CLI alone gets that value, through `env`.

Sandbox requests accept one user text prompt (a string or a single user message),
optionally preceded by one system message. Assistant/developer messages, multiple
user turns, and request `instructions` are rejected with HTTP 422 so history or
instructions cannot be silently dropped. Use the leading system message or
`system_prompt` for instructions. One session runs one activation and does not
resume a previous Claude conversation. Local prompt conversion is unchanged.

Sandbox requests may set `metadata.agent_timeout_sec` to a positive number of
seconds, encoded as a string. This bounds the activation's model and tool work,
capped by the configured `timeout`; missing or invalid values use that ceiling.
Other metadata keys are rejected with HTTP 422. Setup and cleanup keep their
separate limits. The response states the limit that the activation ran under as
`metadata.agent_timeout_sec`, beside `harness_execution`, `claude_code_version` and,
when the runner reported them, `harness_hostname` and `harness_pid`.

The shared `SandboxSession` supervisor stops the harness before reading its
dedicated stdout stream and native transcripts. The runner keeps `events.jsonl`,
`stderr.log`, and `runtime.json` separate from supervisor diagnostics. Close returns the observation bundle, disconnects
borrowed sandboxes, and stops agent-owned sandboxes. The task directory remains
available to the borrowed sandbox's owner for verification. `timeout` bounds
harness execution; setup and close use the limits above. The close response's
`cleanup_confirmed` reports whether harness termination was witnessed or an owned
sandbox was stopped. A false value can accompany successful borrowed-connection
release; the owner must destroy that sandbox and leave the activation ungraded.

The supervisor counts a SIGTERM, SIGINT or SIGHUP as a stop only once `stop.request` exists.
It ignores such a signal that arrives earlier and counts it in its cleanup receipt.
The agent server reports the count in a `harness_signals_ignored` observation gap.
If a harness process dies anyway and nobody stopped it, the observations of an activation that is
returned `failed`, or that ended without Claude Code's `result` event, hold the gap `harness_killed`:
the supervisor left no receipt and the launch shell ended by a signal or its status is unknown, or the
runner exited with 128+N, N up to 64 (it or Claude Code ended by signal N; 137 is also an OOM kill).
The gap is `agent_killed_harness` only with positive evidence that tools signalled the supervisor:
at some point in the turn, the supervisor ignored a stop signal. It does not say that such a signal ended Claude Code:
another kill, such as an OOM kill (137), may have done that.

A sandbox activation that Claude Code ends because a model request failed is returned `failed` with the cause in
`metadata.ng_agent_outcome`. The Environment Server's `agent_outcome_policy` acts on that cause. The cause is
`model_request_error` with the HTTP status that the `result` event of Claude Code states in `api_error_status`. The
text of an event with the terminal reason `blocking_limit` can carry the status of a failed request for the summary of
a compaction instead, as the paragraph on the model's context window below describes. A
request that got no HTTP response, such as a refused connection, ends the turn for an API error without a status, and
the cause is `model_transport_error`. Claude Code 2.1.312 does not wait after the status 400, 413 or 422, and the turn
ends within a second. After 413 it sends no further request. After 400 or 422 it sends the request again without a
wait, each time without one or more of its beta features, and it ends the turn when the last of these requests is
refused. With the agent's default settings it sends three requests in all, and six with `bare: false`. After the status
401, 429, 500 or 503 it repeats the request ten times, and after a refused connection it states ten retries, unless
`CLAUDE_CODE_MAX_RETRIES` in `extra_env` sets another number. In both cases the wait before each retry grows from about
half a second to between 30 and 40 seconds, and the turn ends after about three minutes. An activation that failed for
another reason states no cause, and the Environment Server verifies it.

A turn that Claude Code ended because the model's replies stopped at the per-call output cap is not a failed model
request. Its `result` event states `api_error: "max_output_tokens"` and no status, although every request got a
response. Claude Code 2.1.312 wrote that event after four replies with the stop reason `max_tokens`: the first
reply and three that answered its request to resume. The activation is returned `incomplete` with
`incomplete_details.reason` `max_output_tokens` and the cause `model_output_limit` in `metadata.ng_agent_outcome`,
and the Environment Server verifies it.

An activation that ended on a limit of the agent's is returned `incomplete` with that limit as its cause, and the
Environment Server verifies it: `agent_timeout` when `timeout` stopped Claude Code, and `agent_limit` when Claude
Code ended the turn at `max_turns`. A run that `POST /rollouts/{rollout_id}/stop` ended states no cause.

A turn that ended at the model's context window is returned `incomplete`, without an error, with the
cause `model_context_limit` in `metadata.ng_agent_outcome`. `SimpleResponsesAPIAgent.report_context_limit` writes that
cause: see
[Report a cause; let the environment decide](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#report-a-cause-let-the-environment-decide).
The Environment Server verifies an `incomplete` response,
whatever its `agent_outcome_policy` holds. The agent recognizes four `result` events of Claude Code 2.1.312. In the
first, Claude Code names the overflow of a refused request itself with the terminal reason `prompt_too_long`. In the
second, Claude Code ended the turn itself, with the terminal reason `blocking_limit` and
the text `Prompt is too long`. Its count of the conversation's tokens had reached the context window less 3,000
tokens and the smaller of the per-call output cap and 20,000 tokens, which is 23,000 tokens when the output cap is at
least 20,000. The count is the tokens that the last answered model call reported for its request and its response, and
Claude Code's estimate of the messages after that call. In the runs that showed this event,
`CLAUDE_CODE_MAX_CONTEXT_TOKENS` and `CLAUDE_CODE_AUTO_COMPACT_WINDOW` in `extra_env` set the window to 98,304 tokens.
With `DISABLE_AUTO_COMPACT=1` Claude Code ended the turn at that count without a model request. With automatic
compaction on, it asked the model for the summary of a compaction, and it wrote the event after the endpoint had
refused that request with the status 400. The text of that event goes on with `· automatic compaction failed:` and the
error of that request. The event states no HTTP status in `api_error_status`, so the agent reads the status from that
error. It reads the status in three wordings of Claude Code 2.1.312. The first is `API Error:` and then the status, as
in `API Error: 400` and then the engine's message. The second is `API Error: Request rejected (429)`, and the third is
`API Error: Repeated 529 Overloaded errors`. Claude Code can put a hint before `API Error`, such as
`Please run /login ·` or `Failed to authenticate.` before the error of a request refused with the status 401 or 403.
The agent reads only a status from 400 to 599. It classifies the error by the rules for the fourth event below. So
when the engine refused that request with the status 400 for the context window, the agent reports
`model_context_limit`. Every other error with a status that the agent reads, such as 503, 429 or a 400 for a refused
parameter, leaves the turn `failed` with `model_request_error` and that status. When that request got no complete
response, the error can be one of Claude Code 2.1.312's wordings for such a request: `Request timed out` alone when
Claude Code's own timeout for the request (`API_TIMEOUT_MS`) expired, or else `API Error:` and then
`Unable to connect to API`, `Connection lost`, `Connection closed before the response finished`, `Connection dropped`,
`Connection refused`, `Connection to the API was lost`, `No response from API`, `Request timed out`,
`Stream idle timeout`, `Stream ended without receiving any events`,
`The response stalled before a response was produced`, `The response stopped arriving`,
`Server error mid-response`, `Part of the response never arrived`, `The response stream was malformed`,
`Your computer went to sleep`, `API returned an empty or malformed response`,
`Can't reach the API server`, `No internet route` or `Couldn't connect through your proxy`. The turn is then `failed`
with `model_transport_error`,
as a turn that ended for an API error without a status. A status that the agent reads in the same text wins over
these wordings. `API returned an empty or malformed response (HTTP 200)` can also come from a proxy or gateway that
answers every request sent without streaming with HTTP 200 and a body that is not a message. Claude Code 2.1.312
sends a request without streaming when it retries after a failed stream. With the default `agent_outcome_policy`,
the Environment Server does not verify such a turn, the same as after a 503. A resumed evaluation runs the rollout
again only up to the attempt cap (`NEMO_GYM_MAX_ROLLOUT_ATTEMPTS`). A rollout that reached the cap on this error
shows a fault of the endpoint, not of the model. Where the agent reads neither a status nor one of these wordings,
it reports `model_context_limit`.
In the third, Claude Code ended the turn itself with automatic compaction on: the
terminal reason is `rapid_refill_breaker`, `api_error` is `autocompact_thrashing`, and the text says that the context
refilled to the limit within 3 turns of the previous compaction, 3 times in a row. In the fourth, vLLM refused the
request with the status 400 and a message that names the maximum context length or the maximum model length, such as
`This model's maximum context length is 32768 tokens.` Claude Code states that refusal like a refused parameter: the
text of its `result` event is `API Error: 400` and then the engine's message, which the agent reads. A message that
names the window can also state the request's output budget, which is the number of output tokens that the request
asked for. An example is `40000 in the completion` for a window of 32768 tokens. No prompt fits a request whose output
budget exceeds the whole window, so the engine refused a parameter. When the agent reads such a budget and window from
the message, the turn stays `failed` with `model_request_error`. So does a turn whose request the engine refused with
the status 400 for another reason, such as an unsupported parameter value.

When Claude Code calls Gym's vLLM model server, that server decides whether a refusal that names the window reaches
it. The model server can first send the refused call to the engine once more with a lower output budget. With its
defaults it does that only for an output budget above the whole window (`refit_output_budget_to_window`), not for one
that fits the window (`refit_output_budget_to_prompt`). For an output budget above the whole window it sends no second
call when `refit_output_budget_to_window` is `false`, and in a few other cases, such as a prompt that leaves no output
token. After a second call, Claude Code gets the engine's reply to it, or the model server answers the second refusal
as the next sentences describe. It passes a refusal on to Claude Code when `propagate_context_overflow_errors` is
`true`, and with either value for a call under token capture with `token_id_capture.parent_resolution: source_history`.
Otherwise it answers the request with an empty reply that has the stop reason `max_tokens`. The turn then ends at the
per-call output cap, as the paragraph about that cap describes. A refusal from an endpoint behind `anthropic_base_url`
reaches Claude Code as that endpoint sends it.

`configs/profiles/benchmark.yaml` is a swappable profile for benchmarks whose Resources server supplies no sandbox,
such as HLE. It leaves `resources_server.name` unset (`???`), so Gym composes this agent onto the benchmark's own
agent instance, and each session creates its own sandbox through the `sandbox` provider. That sandbox must reach the
model server by address, so the profile sets `use_absolute_ip: true` and keeps the head server and the agent itself
on `127.0.0.1`: the head server's config endpoint is unauthenticated, and an unseeded request to the agent runs the
harness on the Gym host. It also points the CLI at the `policy_model` Gym model server, which serves the Anthropic
Messages API, with an empty `anthropic_api_key`, and pins `claude_code_version`, which sandbox sessions require. The
profile sets the sandbox's lifetime (`ttl_s`), which OpenSandbox otherwise ends after 10 minutes. Supply the image
in `sandbox_config.image`; set other `sandbox_config` keys under the profile's own instance name,
`claude_code_agent.responses_api_agents.claude_code_agent.sandbox_config`.
It sets `network_access: model_only`, so the sandbox reaches only the model server; the image must
include `bash`.

HLE, HLE Diamond, GPQA and APEX Shortlist need no Environment Server setting: their judges serve no tools, so their
Environment Servers grant the agent none. This agent rejects a required `direct_http` grant with a 422, so a
benchmark whose Resources server serves its tools over direct HTTP does not pair with it as shipped. With
`resources_tool_transports: [mcp]` on its Environment Server, the session takes an MCP grant instead (see
[MCP tool grants](#mcp-tool-grants)), and the profile's `network_access: model_only` then refuses the seed until it
is set to `model_and_tools`.

### Task-container settings

These settings are off by default. They run Claude Code the way a harness started in the task
container runs it, for benchmarks that grade such a harness.

- `instruction_on_stdin` (sandbox sessions): pass the instruction on the CLI's stdin, as Harbor 0.24's
  claude-code agent pipes it, instead of as an argument. It then never appears on a command line that an
  agent's `pkill -f <word from its task>` could match.
- `reasoning_effort`: passed to `--effort` (`low`, `medium`, `high`, `xhigh` or `max`), as Harbor passes
  its reasoning effort. Gym forwards an explicit request effort when `forward_anthropic_reasoning_effort`
  is true or the call carries a training row effort. A row effort of `"none"` selects `--thinking disabled`
  and omits `--effort`.
- `max_output_tokens`: the per-call output cap, as `CLAUDE_CODE_MAX_OUTPUT_TOKENS` (null keeps the CLI's
  default).
- `extra_env`: further client environment, e.g. `{API_TIMEOUT_MS: "3600000", CLAUDE_CODE_AUTO_COMPACT_WINDOW:
  "1000000"}`. The variables the agent sets itself (endpoint, credentials, model, `CLAUDE_CONFIG_DIR`, the
  output cap) are rejected.
- `sandbox_logs_dir` (sandbox sessions): after Claude Code stops, copy its transcripts
  (`CLAUDE_CONFIG_DIR/projects`: one JSONL file for each session and for each subagent, with per-call token
  counts and timestamps, also for a run stopped at its time limit) to `<sandbox_logs_dir>/sessions/projects`
  before the session directory is removed, as Harbor does with `/logs/agent`. The copy runs under `timeout`,
  which the sandbox image must provide. For the copy's time limit and for where a failed copy is recorded, see
  [Keep harness records in a sandbox log directory](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#keep-harness-records-in-a-sandbox-log-directory).
  Default `null` (not copied).
- `allow_root_workdir` (sandbox sessions): accept a task working directory of `/` (images without a
  `WORKDIR`); the runtime and session files stay under `/tmp`, as a harness's own files do there.
- `harbor_system_dependencies` (sandbox sessions): before installing Claude Code, run Harbor 0.24's
  system-dependency step for its claude-code agent: curl, bash, nodejs, npm and procps, each installed with
  the first package manager found (apt-get, dnf, yum, apk) when its commands are missing. Agents under
  Harbor therefore have `node`, `npm`, `ps` and `pkill` even where the task image lacks them. As in
  Harbor, a failed install (a nonzero package-manager exit, or the step's time limit,
  `system_dependencies_timeout_seconds`, default 1800) fails session setup, so the episode is retried rather
  than graded without those tools. With no supported package manager, Harbor only warns, and so does this
  step.
- `report_agent_sandbox_oom` (sandbox sessions): return a `failed` response of the failure kind
  `provider_oom_killed` for a run whose whole sandbox the provider reports killed at its memory limit while
  Claude Code ran, so that the Environment Server's `agent_outcome_policy` decides the episode. By default
  the provider's failure is raised as the run's error, and the episode is not verified. See
  [Report a sandbox killed at its memory limit](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#report-a-sandbox-killed-at-its-memory-limit).
