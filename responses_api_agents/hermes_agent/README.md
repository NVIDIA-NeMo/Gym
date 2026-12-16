# Hermes Agent

Runs [Hermes](https://github.com/NousResearch/hermes-agent) inside a task sandbox through
Gym's agent-session interface. The agent server stays outside as an adapter.

## Configure and run

[configs/hermes_agent.yaml](configs/hermes_agent.yaml) is the default harness definition.
The benchmark owns task data, preparation, verification, and task sandbox settings.
The harness owns its runtime and model/tool loop. The Environment Server binds the two
and closes the agent before verification.

Run from the Gym repository root with Gym and the benchmark's preparation dependencies
installed. For SWE-bench Pro, save this composition as `run.yaml`:

```yaml
config_paths:
  - resources_servers/swebench_pro/configs/swebench_pro.yaml
  - responses_api_agents/hermes_agent/configs/hermes_agent.yaml
  - environment_servers/single_agent_turn_legacy/configs/single_agent_turn_legacy.yaml

single_agent_turn_legacy:
  environment_servers:
    single_agent_turn_legacy:
      resources_server:
        name: swebench_pro_resources_server
      agent_server:
        name: hermes_agent
      resources_tool_transports: []

hermes_agent:
  responses_api_agents:
    hermes_agent:
      enabled_toolsets: [terminal]
```

Supply the `policy_model` Gym Model Server, `policy_model_name`, and `sandbox` provider in
`model-provider.yaml`. The agent's `model` defaults to `${policy_model_name}` and remains
overridable. The sandbox must be able to reach the Model Server.

```bash
python benchmarks/swebench/pro/prepare.py

gym env start --config run.yaml --config model-provider.yaml

gym eval run --no-serve \
  --config run.yaml --config model-provider.yaml \
  --agent hermes_agent \
  -i benchmarks/swebench/data/swebench_pro_benchmark.jsonl \
  -o rollouts.jsonl --limit 3 --concurrency 3
```

The collector calls Environment Server `/run`: seed Resources, seed the agent, call its
rollout-prefixed `/v1/responses`, close the agent, verify, then close Resources. Prepared
flat rows use `single_agent_turn_legacy` with this agent session lifecycle; no additional
materialization script is needed. Collection does not call the agent's compatibility `/run`.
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
Existing [Hermes SWE-Pro recipes](../../benchmarks/swebench/pro/hermes.yaml) remain supported
for compatibility; a new pairing does not need another combined preset.

`configs/profiles/benchmark.yaml` is a swappable profile for benchmarks whose Resources server supplies no sandbox,
such as HLE. It leaves `resources_server.name` unset (`???`), so Gym composes this agent onto the benchmark's own
agent instance, and each session creates its own sandbox through the `sandbox` provider. That sandbox must reach the
model server by address, so the profile sets `use_absolute_ip: true` and keeps the head server and the agent itself
on `127.0.0.1`: the head server's config endpoint is unauthenticated, and an unseeded request to the agent runs the
harness on the Gym host. Hermes derives the sandbox's lifetime from its own timeouts. Supply the image in
`sandbox_config.image`; set other `sandbox_config` keys under the profile's own instance name,
`hermes_agent.responses_api_agents.hermes_agent.sandbox_config`.
It sets `network_access: model_only`, so the sandbox reaches only the model server; a search preset
overrides it with `model_and_tools`.

HLE, HLE Diamond, GPQA and APEX Shortlist need no Environment Server setting: their judges serve no tools, so their
Environment Servers grant the agent none. This agent rejects a required `direct_http` grant with a 422, so a
benchmark whose Resources server serves its tools over direct HTTP does not pair with it.

## Configuration example

```yaml
hermes_agent:
  responses_api_agents:
    hermes_agent:
      entrypoint: app.py
      resources_server: null
      model_server:
        type: responses_api_models
        name: policy_model
      model: ${policy_model_name}
      enabled_toolsets: [terminal, file, code_execution]
      max_turns: 30
      concurrency: 32
      temperature: 1.0
      sandbox_provider: sandbox
      sandbox_config:
        image: my-agent-image
        ttl_s: 3600
        workdir: /workspace
      system_prompt: |
        your system prompt here.
```

| field | default | description |
|-------|---------|-------------|
| `enabled_toolsets` | `null` (all) | forwarded to `AIAgent(enabled_toolsets=...)` |
| `disabled_toolsets` | `null` | forwarded to `AIAgent(disabled_toolsets=...)` |
| `model` | `${policy_model_name}` in the default YAML | served model ID; configs that omit it retain the legacy `model_server.name` fallback |
| `resources_server` | `null` | required only for the agent's compatibility `/run`; Environment Server binds Resources for agent sessions |
| `max_turns` | `30` | maps to `AIAgent.max_iterations` |
| `concurrency` | `32` | max simultaneous `run()` calls |
| `temperature` | `null` | sampling temperature passed to `AIAgent`; request `temperature` overrides it, including `0.0` |
| `terminal_backend` | `local` | sets `TERMINAL_ENV` (process-global); `local`, `docker`, `daytona`, `modal`, `ssh` |
| `terminal_timeout` | `60` | sets `TERMINAL_TIMEOUT` (process-global); per-command wall-clock seconds |
| `sandbox_provider` | `null` | named provider used to create an agent-owned sandbox when Resources does not supply `sandbox_access` |
| `sandbox_config` | `{}` | `SandboxSpec` fields used with `sandbox_provider`; ignored when Resources supplies a sandbox |
| `network_access` | `inherit` | egress of an agent-owned sandbox: `inherit` (the provider's network), `model_only` (only the Model Server's host), or `model_and_tools` (also each MCP grant's host). OpenSandbox only; a session that borrows a sandbox rejects any other value than `inherit`. The Agent Server builds Hermes's runtime and uploads it, so a restricted sandbox needs no network for setup (see below). A borrowed sandbox relies on its owner's network policy. Under `model_only` a required MCP grant is refused at seed with a 422, since the policy would block its host; under `model_and_tools` a grant at an address the sandbox cannot reach, such as loopback, refuses the seed. A model URL the sandbox cannot reach (such as loopback without `use_absolute_ip`) also refuses the seed with a 422. The policy is only as strong as the OpenSandbox server's egress mode: in `dns` mode a hard-coded IP bypasses it, and full isolation needs `dns+nft`. |
| `sandbox_runner_timeout_seconds` | `21600` | bounds one sandbox activation; the episode deadline still applies |
| `model_call_stale_timeout_seconds` | `null` | Hermes' `providers.custom.stale_timeout_seconds`: seconds one model call may run without a response before Hermes drops and retries it; after five drops in a row the call fails. Calls are not streamed, so it bounds the whole call, thinking included. Unset, Hermes decides from the model's name and the Model Server address: 180 to 600 seconds for a name on its reasoning-model list (such as `qwen3-*` or `deepseek-r1`), otherwise no limit at a local or private address and 90 seconds elsewhere (up to 240 for long prompts). Set it to give every model the same limit, for example when comparing models or harnesses; at or above Hermes' request timeout (1800 seconds) only that timeout is left |
| `system_prompt` | `null` | joined with request `instructions` and the first input system message, in that order; appended to Hermes' built-in prompt |
| `session_close_retry_window_seconds` | `300` | how long a successful close's fence and saved reply last; retries do not extend it |
| `return_session_trajectory` | `true` | sandbox sessions: the close also returns Hermes' own turns as the session's trajectory (see [Session trajectory](#session-trajectory)); a continued session returns it whatever this says |
| `checkpoints_enabled` | `false` | turns on Hermes' own checkpoints (`checkpoints.enabled` in its config); unrelated to Gym's partial-rollout checkpoints, which this agent joins as restart-only |

The model-server url is resolved at request time and passed to `AIAgent(base_url=..., api_key="gym")`. <!-- pragma: allowlist secret -->

Host and sandbox execution use the same request rules. User tasks remain user messages.
Request `model` must match the configured model. Unsupported non-default controls return
HTTP 422, including `top_p` (even `1.0`), `store`, `service_tier`, and request metadata.
`max_output_tokens` also returns 422: Hermes does not enforce a total response token budget.
Config `max_tokens` limits each model call, including the truncation retries where Hermes would otherwise
double it, so a truncated tool call is retried at the same budget before the turn ends at the model's output limit. `context_length` sets Hermes' `model.context_length`, the window context compression reads (at `compression_threshold` of it, raised to at least 0.75 below 512,000 tokens; `compression_threshold_tokens` sets an absolute trigger below that). Hermes refuses windows under 64,000 tokens. Unset, Hermes probes the endpoint, which the Gym model server does not answer, and assumes its built-in window for a model name it recognizes, else 256,000 tokens (the previous pin assumed 128,000), so set it for models with a smaller window. `developer` messages
are rejected.

Hermes ends a failed turn with a `failure_reason`. Gym reports `truncated` as `model_output_limit`, and
`context_overflow` as `model_context_limit` when compression ran out of room or is turned off; both keep their
partial trajectory for verification. A compression call that timed out and an output cap the endpoint rejected
carry the same reason but stay infrastructure failures. When Hermes stops
continuing a truncated reply, Gym keeps each continuation fragment (with its token IDs) instead of the single
stitched reply Hermes writes.

The usage of a response counts every model call of the run: the root agent's, its context compression calls, and
the calls of the agents its `delegate_task` calls start, which Hermes counts on each delegated agent and not on the
root. When a delegated agent's count cannot be read, that count is reported as unknown and the worker records the
gap `delegated_usage_unavailable`.

Hermes retries a model call it dropped at its stale timeout, so a run can complete after one. The worker records
each dropped call, and the response's failure report carries it as an observed harness failure
(`model_transport_error`, operation `model_request`, stage `agent`) numbered within its invocation. It is an
observation: the response keeps its status and the episode is not retried because of it.

A sandboxed Hermes process that ends before it writes its output is returned as well, as a `failed` response with
its cause, once the sandbox confirms that the output file is absent. Stopped at its deadline, the cause is
`agent_limit`: the shared `agent_outcome_policy` verifies it, as it does any agent limit, and a deployment that
excludes timed-out runs maps `agent_limit` to `fail`. Killed by a signal, the cause is `agent_run_error`: the
shared policy fails it without grading or repeating it, and a deployment maps `agent_run_error` to `verify` or
`retry` in `agent_outcome_policy.by_failure_kind`. Either way the response's failure report carries the run as a
harness failure (operation `hermes.run`, stage `agent`), also when the policy goes on to grade it.

An exit status does not say that a signal ended the process: one that exits with 137 of its own accord and one
that SIGKILL ended report the same status. So the worker runs under a small waiting parent, which records in
`worker_exit.json` beside the output whether a signal or an exit code ended it, and the run counts as killed only
with a recorded signal that matches the exit status. The parent forks before Hermes is loaded, so an
out-of-memory kill takes the worker and leaves the parent to write the record. A kill that takes the parent too
(a command that kills every Python process, for example) leaves no record. Any exit without output and without
that record, such as 1, 255 or an unexplained 137, may be a harness that never started, and stays an error. So
does an output that could not be read: one that is there is read once more, and a second failure is the
transfer's own error; one in a folder the sandbox user cannot search is not taken for absent.

Images: user messages, earlier user turns included, may hold base64 data-URI `input_image` parts (PNG, JPEG, GIF
or WebP). Each is checked with `nemo_gym.core.MediaFile`, and its media type is corrected to match its bytes. Hermes
gets them as Chat Completions `image_url` parts in their original order and sends them to the model unresized.
It preserves `auto`, `low`, and `high` detail; Responses-only `original` maps to `high`, the closest Chat level.
No files are staged in the sandbox. Image URLs, file IDs, malformed or unsupported images, and
images outside user messages return HTTP 422. Use a vision model: Hermes passes the images on as given, and a
text-only deployment rejects the request. The response output keeps only each message's text, while the session
conversation in the agent observations keeps the images, so base64 data makes those records large. Hermes estimates
context use from message length, base64 included, so images weigh heavily in its preflight compression check on a
long history. Hermes' vision tools, images returned by MCP tools, and token capture with images are not qualified.

Compatibility: the host path previously let config `system_prompt` replace the dataset's
system message and ignored request `temperature`. It now combines the prompts and honors
the request temperature, just like sandbox execution. These changes can affect scores.
Remove unsupported fields that older versions silently ignored.

## Runtime and model requirements

Sandbox sessions live in the memory of the worker that seeded them. With several agent workers, session routing sends each session's requests to the worker that seeded it. Calling the agent's `/run` directly keeps no session.

Training and evaluation use Hermes v0.23.2 (`ae2a81ccc00e`), pinned in this agent's `pyproject.toml`. The Gym server uses its own Python environment. The Hermes worker uses the same Python 3.14.7 on the host and in the sandbox, alongside the upstream release's frozen dependency lock, including MCP. On the first host run, the server fetches the pinned source into Gym's cache and runs `uv sync`.

Presets that run this agent's host path inside a task image (`harness_agent` with `agent: hermes`, the AnySWE,
AnyTerminal and CVDP bundles) need that worker beside the image's Gym interpreter, at `<sys.prefix>/hermes-runtime`.
The AnySWE, AnyTerminal and CVDP deps scripts build it. For a `harness_agent` image or bundle, run
`python -m responses_api_agents.hermes_agent.scripts.prepare_portable --prefix <that interpreter's sys.prefix>
--target x86_64-unknown-linux-gnu` from a Gym checkout. Without it, every rollout installs Hermes on first use, which
needs `git`, `uv`, and network access in the task sandbox. The previous pin only needed Gym's dependencies there. The
runtime needs glibc 2.28 or newer, so musl images such as Alpine cannot run it.

At seed time the Agent Server stages a standalone Python interpreter, the upstream source (including runtime assets), and hash-verified wheels for the sandbox architecture and C library. It caches archives under `sandbox_python` and reuses an installed runtime after an import check. The Agent Server needs `git`, `uv`, and access to GitHub and the package index. The task sandbox needs Linux, `bash`, `tar` with gzip, and access to the configured Model Server. On glibc-based images the release requires glibc 2.28 or newer for its locked wheels. A seed on an older or undetected glibc is refused with a 422 that names the detected version, so the episode is not retried. Musl uses a separate wheel target.

Sessions use MCP tool grants and reject other required grants. Each granted MCP server is added to that session's Hermes configuration, so the sandbox must reach it at the granted URL, usually the Resources Server's `/mcp` endpoint. An activation fails before its first model call when a required server does not connect. Hermes v0.23.2 exposes MCP tools as `mcp__<server>__<tool>`, the form Gym strips before verification. Built-in tool names can change between releases (for example, `todo` became `todo_list`). The session token in each grant is readable inside the sandbox and gives access only to that episode's tools.

A Harbor task can declare tools of its own: `[[environment.mcp_servers]]` and `skills_dir`, which the `harbor` environment server leaves in `/tmp/.nemo-gym/task.json` in the borrowed sandbox. A session reads that file at seed and declares `supports_task_tool_context`, so the environment server gives it such a task. Each MCP server of the task is added to the session's Hermes configuration under its own name and is required, like a required grant (a `url` server over streamable HTTP, or SSE when the task says so; a `stdio` server started by Hermes in the sandbox); one that a grant already names keeps the grant's connection. `skills_dir` is added to Hermes' `skills.external_dirs`. A declaration Hermes cannot be given refuses the seed: a server without a name or endpoint, a name of a Hermes toolset, two server names Hermes writes with one tool prefix (`foo-bar` and `foo_bar`, among the grants and the task's servers together), a relative `skills_dir`, or a server or the skills that `disabled_toolsets` turns off (a server under its name or `mcp-<name>`, the skills as `skills` or `skills_tools`, and either through `all` or `*`). Only a file that is confirmed absent means the task declares nothing: a file or folder the sandbox user cannot read fails the seed, and a read the sandbox did not finish fails it with a harness failure (`provider_command_timeout`, operation `hermes.read_task_context`, stage `seed`), rather than run the task without its tools.

Hermes repairs tool names and can execute a duplicate call just once. With model-server capture enabled, Gym records the original sampled reply. For inline training, Gym compares the ordered function names and serialized arguments in that reply with the assistant message Hermes saves. If they differ, the saved message gets no token arrays. NeMo-RL skips such messages when building its loss. If the latest assistant turn lacks a usable token prefix, the next request sends the full history without earlier token arrays so the worker renders the repaired turn and its tool result. Earlier samples keep their arrays in the returned trajectory.

Hermes also renames IDs on parallel tool calls. By default, an ID rename drops the inline token arrays for that turn. Set `retain_inline_tokens_on_tool_id_change: true` on the Hermes agent only after verifying that the chat template omits both tool-call and tool-result IDs. This preserves the turn’s sampled arrays when only the IDs change. The model server can reuse those tokens for the next prompt. Hermes can also reformat arguments when it sends a saved message again. NeMo-RL checks prefix continuity and can reject or truncate a sequence when the rendered tokens differ.

With NeMo-RL token capture enabled, fingerprint matching can mask a rollout if it cannot match the rewritten history. To keep changed contexts in separate training rows, set `token_capture.forest.enabled: true`. RL sets Gym's parent resolution to `source_history` automatically. The default `token_capture.forest.selection_policy: returned_history` can reject rewritten output. Choosing `all_captured` includes eligible original calls, including discarded retries and captured compression calls, and separate rows can repeat the same prompt history.

The worker exports a genuine `terminal_response_id`, used as the agent response's existing `id`, only when it
witnesses the actual
retained final assistant object and its served model response. This also covers inline thinking that Hermes
separates into reasoning and visible answer. Unknown, copied, synthesized or later rewritten rows keep a local
response ID; selection can then fail closed unless a genuine explicit terminal identity is available. Delegated
calls never supply their parent's terminal identity. With Forest, later rewritten prompts can start separate roots; they
do not reuse sampled tokens for different model-visible text.

A session seeded with `continuation: {mode: resume_harness_session}` accepts several activations, numbered by the `x-ng-agent-activation` header, for example the steps of a multi-step task folder under the Harbor Environment Server's `turn_sessions: continue`. Each activation runs a new Hermes process in the same sandbox, started from the conversation the previous one left (its model context after any compaction, with tool calls, tool outputs and token IDs) and the first activation's system message. A later activation sends only new user messages and keeps the first one's instructions and temperature. Its response holds only its own output, the same `metadata.harness_session_id` as every other activation of the session, and that activation's own records under a root invocation record tagged with it. An activation whose budget (`metadata.agent_timeout_sec`) ends before or while Hermes runs returns `status: incomplete`, and the session accepts the next one. The close returns one invocation per activation (`root`, then `activation-2`, and so on), each tagged with its activation, and `cleanup_confirmed` once the last Hermes process is known to have stopped. Files in the sandbox carry over. Shell state does not: the working directory, environment variables and background processes of the previous activation's process end with it, so a step that needs a server from an earlier step must start it again.

The Hermes runner and the model's terminal tool execute as the same user in the same sandbox. The host reads the final result, including token IDs, from `/tmp/nemo-gym-hermes-sessions/<session-id>/output.json`; commands issued by the model can also write that file. Sandbox mode is suitable for evaluation, but it must not be used to produce RL training data until results are returned through a channel the model cannot modify.

### Session trajectory

The close of a sandbox session returns the session's trajectory: one turn per model response Hermes received from its own model calls, in the order it received them, across every activation of a continued session. Each turn has the assistant message of that response (content and tool calls), its reasoning, the invocation that made the call (`root`, `activation-2`, a delegated child), and a reference to the captured model call by its response ID. The runner records a turn where the response arrives, so nothing is matched afterwards by position, time or content. An environment that adds its own evidence to the agent's trajectory, such as the model calls of a judge, adds it to this record.

The turns hold no `question` and no token arrays: the request and the full response of each turn stay in the captured model call it references. The summary calls of a compaction are not turns; they stay on the compaction record. A model call that failed, or that was still in flight when the activation was stopped, returned no response and is not a turn.

The trajectory is returned only when it is exact for the whole session. Every turn needs an assistant message and a response ID that no other turn has, and each invocation's turns must be the responses the runner listed for it, less its compactions' summary calls. If any activation ran Hermes and does not meet this (a process stopped before it wrote its output, a response without an ID, a response that is not a Chat Completions message), the close returns no trajectory and rollout collection builds one turn per captured model call from the invocation records, as it does with `return_session_trajectory: false`. An activation whose budget ended before Hermes started made no model call and adds no turn.

## Local compatibility

Calls without an agent session run Hermes on the agent-server host. They do not operate on
a Resources-owned task sandbox. The agent's compatibility `/run` requires an explicit
`resources_server`; agent sessions and direct `/v1/responses` do not.

The default YAML now selects composition with an Environment Server rather than acting as an unbound legacy
swap source. Legacy swap configurations must explicitly restore
`resources_server: {type: resources_servers, name: "???"}` on the agent. Existing bound
recipes, including `hermes_math` and `swebench/pro/hermes`, keep their bindings.

For the existing host-side math example, put `policy_base_url`, `policy_api_key`, and
`policy_model_name` in `env.yaml`, then run:

```bash
gym env start --config environments/hermes_math/config.yaml --model-type openai_model

gym eval run --no-serve \
  --config environments/hermes_math/config.yaml --model-type openai_model \
  --agent hermes_math_agent \
  --input environments/hermes_math/data/example.jsonl \
  --output hermes_agent_rollout.jsonl --limit 1
```

Example math rollouts are in `environments/hermes_math/data/example_rollouts.jsonl`.
For the local adapter, terminal provider failures retain their response and observation evidence and reach verification. The returned rollout is always masked (`mask_sample: true`, `failure_kind: agent_request_failed`), even if the verifier awards a positive reward, so provider failures remain excluded from scores. Agent sessions report the failure cause; the Environment Server's `agent_outcome_policy` decides whether to verify, retry, or fail without grading. Worker and cleanup failures remain execution errors. Correlated model requests carry an invocation header through SDK retries, including attempts without a response ID.
