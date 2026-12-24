# Stirrup Agent

A NeMo Gym responses API agent that runs the [Stirrup](https://github.com/ArtificialAnalysis/Stirrup) agent loop.
It is benchmark-agnostic: the task prompt, the task tools and the sandbox come from the environment. GDPVal
(`benchmarks/gdpval/`) is the benchmark that uses it.

## How it works

Stirrup runs only in agent sessions, seeded by an environment server with these grants:

- `sandbox_access`: the task sandbox, owned by the resources server. Without it, the agent starts its own sandbox from
  `sandbox_provider` and `sandbox_config`. At seed, the agent uploads a Python runtime with the server's Stirrup
  version, built on the agent's host, to a directory outside the working directory, and stages `sandbox_runner.py`
  with the modules it imports. The sandbox needs no network access or Python of its own.
- At most one `direct_http` tool access: the resources server's routes and the session cookies. A request with `tools`
  needs it, unless its only tools are ones the runner answers itself: the web tools (see [Web tools](#web-tools)) and,
  with `gdpval_completion_record`, GDPVal's finish tools (see [GDPVal completion record](#gdpval-completion-record)).

The sandbox must be x86_64 or aarch64 Linux with glibc 2.28 or newer, `bash`, and `tar` with gzip. musl images, such as
Alpine, and older glibc are not supported: `imageio-ffmpeg` publishes no musllinux wheel, and the Pillow version in
`pyproject.toml` publishes only manylinux_2_28 wheels. The agent's host builds the runtime with `uv` and caches it under
`sandbox_python` in Gym's `cache_dir`. Building needs the Python package index and the python-build-standalone
releases on GitHub; `HTTPS_PROXY` and `UV_PYTHON_INSTALL_MIRROR` apply, and a host that cannot download the Python
build can be given the file in that cache directory.

The activation (`/ng-rollout/<id>/v1/responses`) runs `sandbox_runner.py` in the sandbox under Gym's process
supervisor. The runner builds Stirrup's messages from `responses_create_params.input` and gives the model:

- `code_exec` (unless the config sets `code_exec: false`), which runs each command in a fresh shell in the working
  directory (`cd <workdir> && ( timeout -k 10 300 bash -c ... )`), so files persist and shell state does not;
- `view_image` (only when the config sets `view_image: true`), which shows the model an image file in the sandbox.
  See [Viewing images](#viewing-images);
- the request's `tools`, each posted to `{base_url}/{name}` with the session cookies. A 400 or 422 answer goes back to
  the model; any other error fails the episode. The tools named in `finish_tool_names` end the episode.

The model server is reached directly from the sandbox, so its address must be reachable from there, unless a
[model server sidecar](#model-server-sidecar) serves the model inside the sandbox. The trajectory comes back as the
response's output items; verification belongs to the resources server.

If the model server rejects a request as invalid (HTTP 400, 413 or 422, such as a context overflow), the episode ends
there. The response carries the turns completed so far, with `status: failed`, an `error` and
`metadata.stop_reason: model_error`, and the resources server verifies it. Any other model server error fails the
episode.

The one exception is opt-in: with `context_overflow_recovery` on, an HTTP 400 or 413 rejection that carries the error
code `context_length_exceeded` does not end the episode while Stirrup can still drop a completed turn. See
[Context overflow recovery](#context-overflow-recovery).

An environment server can end a run early with `POST /rollouts/{rollout_id}/stop`, for example once the task has
ended (`end_on_task_state`). The run then ends as it does at its time limit, but the response metadata carries
`ng_rollout_stop` in place of `stop_reason: wall_time`. A stop with `completed: true` answers `status: completed`, and
any other stop keeps `status: incomplete`. When a run ends while a turn's tool calls run, at the time limit or on a
stop, the response ends with that turn's reply, and those calls have no answers. A stop that ends the runner before
it writes anything (during the seed, before the activation or while the runner starts) answers with no output items.

## Configuration

`configs/stirrup_agent.yaml` is the stand-alone config. Keys:

| Key | Default | Meaning |
|-----|---------|---------|
| `model_server` | required | The policy model. |
| `agent_max_turns` | `250` | Turn cap for the agent loop. A run that uses every turn without a finish call answers `status: incomplete` with `metadata.stop_reason: max_turns`. |
| `concurrency` | `32` | Maximum concurrent episodes. |
| `temperature` | `0.6` | Sampling temperature when the request sets none. |
| `finish_tool_names` | `null` | Request tools that end the episode when they succeed; `null` uses Stirrup's own finish tool. |
| `code_exec` | `true` | Whether the model gets the `code_exec` shell tool. Off when the request's tools are the only tools the task allows (EnterpriseOps-Gym). |
| `view_image` | `false` | Whether the model gets the `view_image` tool, for vision models. It does not need `code_exec`. See [Viewing images](#viewing-images). |
| `view_image_roots` | `[]` | Absolute paths of directories, besides the working directory, whose image files `view_image` may read; `["/"]` allows any path. See [Viewing images](#viewing-images). |
| `sandbox_install_timeout_seconds` | `900` | Bound on building, uploading and installing the runtime at seed. |
| `sandbox_runner_timeout_seconds` | `12600` | Bound on one episode; a request's `metadata.agent_timeout_sec` (as Harbor task rows carry) can shorten it, never extend it, and the response metadata records the applied `agent_timeout_sec`. At the limit the response carries the turns completed so far, with `status: incomplete` and `metadata.stop_reason: wall_time`. |
| `session_close_timeout_seconds` | `30` | Bound on each cleanup phase at close. |
| `model_sidecar` | `null` | Serve the policy model from a sidecar of the task sandbox; see [Model server sidecar](#model-server-sidecar). |
| `web_tools` | `null` | Answer the request's web search and page fetch tools in the runner over Exa's API shapes; see [Web tools](#web-tools). |
| `gdpval_completion_record` | `false` | Answer GDPVal's `finish` and `abandon_task_finish` in the runner by writing GDPVal's completion record in the sandbox; see [GDPVal completion record](#gdpval-completion-record). |
| `completion_token_buffer` | `1000` | Safety margin (in tokens) reserved when sizing `max_completion_tokens` per call. |
| `image_token_estimate` | `1536` | Prompt tokens counted per image when sizing `max_completion_tokens`; the base64 bytes are not counted. |

### Model server sidecar

With `model_sidecar` set, the policy model's Gym server runs in a sidecar container of the task sandbox and the runner
calls the model there. A sandbox the agent starts declares the sidecar itself. A lent sandbox must declare it already,
as the GDPVal resources server does with `sandbox_config.sidecars` (see `resources_servers/gdpval/README.md`).
`max_lifetime_s` must cover `sandbox_runner_timeout_seconds` and `session_close_timeout_seconds`.
[Sandboxes](../../fern/versions/latest/pages/infrastructure/sandbox/index.mdx#model-server-sidecar) has the
requirements and what a stop that fails reports.

### Web tools

With `web_tools` set, the runner answers the request's `web_search` and `fetch_web_page` tools itself (the names are
`search_tool` and `fetch_tool`), so they need no route to the resources server. It sends Exa's `/search` and
`/contents` request shapes to `base_url`, and the replies keep the shape of the GDPVal resources server's tools.
`web_tools` takes no API key and the runner sends none, so no search key reaches the sandbox: `base_url` must be an
endpoint that adds the key itself, such as a search proxy the sandbox can reach. A `base_url` that is a path, such as
`/exa`, is a route of the resources server behind the session's tool access, called with its cookies.

The model reads `search_description` and `fetch_description` for these two tools, which name no provider, instead of the
description in the request. Names and parameters stay as the request has them.

Search sends `numResults` (5), `type` (`auto`), highlights and `exclude_domains`. Page fetch asks for at most
`max_characters` of text. `exclude_domains`, `blocked_patterns` and `blocked_url_substrings` refuse a query or URL, and
search drops the results that match. `exclusions_fpath` adds the rules of an exclusion file in the format of
`benchmarks/hle/search_exclusions.json`. The agent server reads it at startup from its own directory, so a relative path
starts at `responses_api_agents/stirrup_agent`:

```yaml
web_tools:
  base_url: http://search-proxy:8000
  exclusions_fpath: ../../resources_servers/gdpval/search_exclusions.json
```

These rules are a guard in the runner, not the enforcement point. With `code_exec` the model's shell can call
`base_url` itself and bypass them, so an evaluation that must keep pages out enforces the exclusions at the endpoint,
outside the sandbox.

### GDPVal completion record

For a sandbox with no route to the GDPVal resources server, `gdpval_completion_record: true` makes the runner answer
`finish` and `abandon_task_finish` itself: it checks the call as the routes do and writes GDPVal's completion record in
the sandbox, which the resources server reads at `/verify`. It takes both settings together, and `finish_tool_names` must
include both tools, so the run ends on a recorded call:

```yaml
gdpval_resources_server:
  resources_servers:
    gdpval:
      sandbox_config:
        completion_record: true
gdpval_stirrup_agent:
  responses_api_agents:
    stirrup_agent:
      gdpval_completion_record: true
      finish_tool_names: [finish, abandon_task_finish]
```

The sandbox must be one GDPVal lends: the agent refuses to start one itself, since GDPVal would never read its record.
A call that names missing files, or whose record would be larger than 256 KiB, reaches the model as a failed call it can
fix. The model's shell can also write the record, so GDPVal scores a record that is missing, malformed, too large or
names files that are not there as no submission.

## Viewing images

With `view_image: true` the model gets a `view_image` tool that shows it an image file in the sandbox. It is off by
default and meant for vision models: a model server whose model takes no image input rejects the request that carries
the image, and a rejected request ends the episode. It needs the session's working directory: without one, a run with
`view_image: true` stops before it starts. The tool needs no shell, so it also works with `code_exec: false`:

```yaml
stirrup_agent:
  responses_api_agents:
    stirrup_agent:
      view_image: true
      code_exec: false  # optional: only the request's tools and view_image
      view_image_roots: [/tmp]  # optional: image files under /tmp too
```

- The model names the file by its path in the working directory (`charts/q3.png`) or by an absolute path inside it.
  A path that resolves outside the working directory (an absolute path elsewhere, `..`, a symbolic link out of it) is
  refused with the same answer whether the file exists or not. The runner checks the file it opened as well
  (`/proc/self/fd` on Linux, `F_GETPATH` on macOS), so a directory swapped for a symbolic link between the check and
  the open cannot lead the read out. PNG, JPEG, GIF, WebP, BMP and TIFF files can be viewed.
- `view_image_roots` lists more directories the tool may read from, as absolute paths, for tasks whose files are not in
  the working directory, such as pages rendered to `/tmp`; `["/"]` allows any path, as the `view_image` of Stirrup's
  E2B backend reads. The tool's description names the directories. A relative path is still taken from the working
  directory, every other check applies in those directories too, and a path outside all of them is refused as above.
- The tool answers in text (`Viewing image at path: <path>`), and Stirrup sends the image in a user message right
  after that answer, re-encoded as a PNG of at most one megapixel. `image_token_estimate` counts it toward the
  completion budget.
- The file is read, checked and encoded in a worker thread, once: every later model request and the response reuse
  that PNG. A file over 32 MiB, a FIFO or a device is refused before it is read.
- A file that cannot be shown (outside those directories, missing, a directory or another special file, too large,
  unreadable, not an image, or an image whose data does not decode) is a failed call with a one-sentence answer, and no
  image reaches the model. The episode goes on.
- The response's output items keep each image the model was sent, viewed or in the task's input, as an `input_image`
  part with the data URL of the PNG the model got.

Gym's ATIF converter (`nemo_gym/trajectory/atif_export.py`) takes text content only, so a run with an image in its
transcript is not graded where the transcript goes to ATIF: the `harbor` environment server masks the turn as
`harbor:trajectory_export_failed` instead of running the task's verifier, the `reward_hacking_judge` resources server
masks its verdict, and `gym eval export atif` fails on the rollout. Use `view_image` where a resources server grades
the response or the sandbox's state, not on Harbor task folders.

## Dynamic `max_completion_tokens` sizing

Stirrup's `ChatCompletionsClient` sends a static
`max_completion_tokens = self._max_tokens` on every call.  For long-context
models (Ultra V3, Qwen3-Coder-30B's 131K, etc.), this can exceed
`max_model_len − prompt_tokens` once the prompt grows, and the server
returns an HTTP 400 (or `finish_reason=length` with zero output) that the
agent cannot recover from.

The wrapper ships a `DynamicMaxTokensChatCompletionsClient`
(`nemo_client.py`) that, on every request:

1. Estimates the input tokens from a character count of the whole serialized history and tool schemas, tool
   calls included.
2. Computes `max_completion_tokens = context_window − input_tokens − completion_token_buffer`.
3. Replicates upstream's response parsing but does **not** raise
   `ContextOverflowError` on `finish_reason=length`; the agent loop
   terminates normally via the `finish` tool or `max_turns`.

`completion_token_buffer` absorbs the residual gap between our estimate and the exact prompt the server renders
(chat-template wrappers, tool-schema injection). The default `1000` works in practice; raise it (e.g. 2000–5000) if
you see sporadic HTTP 400 responses at the vLLM proxy.

Each image counts as `image_token_estimate` tokens (default `1536`) instead of its base64 length. A model that spends
more than that on an image takes the difference out of `completion_token_buffer`, so the buffer has to cover
`N_images × (real tokens per image − image_token_estimate)`. For high-resolution screenshots or many images, raise
`image_token_estimate` to the model's real per-image cost, or raise the buffer. `input_video` parts are not covered:
stirrup serializes them as `file` parts, which are still counted by their characters.

The character estimate can substantially overcount retained reasoning, so the client still dispatches the configured
completion floor; the hard completion cap always applies.

### Client and agent options

These are constructor arguments of `DynamicMaxTokensChatCompletionsClient`
(`nemo_client.py`) and `NeMoAgent` (`nemo_agent.py`).

| Argument | Default | Description |
|---|---|---|
| `min_completion_tokens` (client) | `1024` | Target per-call completion floor. The hard cap always applies, and the approximate estimate keeps this floor even when it exceeds the context. Agents that write a whole script or deliverable in one tool call may need a higher floor: a 1024-token completion cannot reliably hold one. |
| `prompt_estimator_truncate_history_thinking` (client) | `None` | Estimator-only. When `True`, the character estimate drops completed reasoning from assistant turns before the last user turn, as Nemotron's template does. It is never sent to the provider and never changes the recorded history. |
| `truncation_recovery` (client) | `False` | When `True`, a turn that uses its whole completion budget without a schema-valid tool call is followed by one turn that requests thinking off and appends a one-time instruction to act now. The instruction is sent to the model but not recorded in the trajectory. |
| `context_overflow_recovery` (client) | `False` | When `True`, a request the model server rejects with HTTP 400 or 413 and the error code `context_length_exceeded` does not end the episode while a completed turn can still be dropped: Stirrup drops the latest one and sends the request again. See [Context overflow recovery](#context-overflow-recovery) for the model server settings it needs and what bounds repeated recovery. |
| `min_compaction_summary_words` (agent) | `1` | Minimum word count for a context-compaction summary, counted after a leading `<think>` block is stripped. The agent makes up to 3 summary attempts (the last one without tools) and never replaces the history with an unusable summary: when every attempt is unusable, the episode ends as a failed response on the turns so far, classified `agent_invalid_output`, so it is graded as the model's result and not retried. |
| `context_summarization_cutoff` (agent) | `0.7` | Fraction of the context window, above 0 and at most 1, at which Stirrup replaces the history with a summary. `None` never summarizes, so an episode that reaches the context limit ends there. See [Keeping the recorded history](#keeping-the-recorded-history). |
| `strip_unparsed_tool_blocks` (client) | `True` | When `True`, a tool-call block the provider's parser left in an assistant turn's text is removed from the history sent back to the model. |

Thinking control (`enable_thinking`, and the thinking-off turn of
`truncation_recovery`) is sent as `extra_body.chat_template_kwargs`. It only
takes effect if the model server passes request `chat_template_kwargs` through
to vLLM.

### Context overflow recovery

With `context_overflow_recovery: true`, a request the model server rejects with HTTP 400 or 413 and the structured
error code `context_length_exceeded` is handed to Stirrup's own overflow handling. Stirrup removes the latest
completed turn from the history and sends the policy call, or the compaction summary request, again. Only the error
code counts, not the message text; every other rejection ends the episode.

Stirrup never removes the original task or anything before the latest compaction summary, and at least one completed
turn must remain after that point. When no further turn can be removed, the episode ends as any rejected request
does: `status: failed`, `metadata.stop_reason: model_error`, and the model server's own status and message. If the
rejected request was a compaction summary request, the turn completed just before it is missing from the output
items, although its model call, token usage and tool executions are reported.

The model server has to be set up for it. For `vllm_model`:

- `propagate_context_overflow_errors: true`, so that the rejection reaches the agent. With the default, an overflow
  comes back as an empty `finish_reason=length` completion and nothing is recovered.
- A budget fit such as `refit_output_budget_to_prompt: true`. The same error code is sent when the prompt fits and
  only the prompt plus the requested output budget overflow, which this client can cause because it keeps its
  `min_completion_tokens` floor past its own estimate. With the fit, the model server answers that case by lowering
  the budget itself, so a turn is dropped for a prompt that alone fills the context window and not for a budget the
  model server could have lowered.

A dropped turn is absent from the response's output items, but it did run: its model call, token usage and tool
executions stay in the reported evidence, although no output item refers to those tool executions, and whatever its
commands changed in the sandbox stays changed. Stirrup counts turns by the assistant messages still in the history,
so a dropped turn is refunded against `agent_max_turns` and an episode can make more model calls than that limit. A
turn that is redone can overflow again, so recovery can repeat without progress. Only the wall-clock limit
`sandbox_runner_timeout_seconds` bounds that, and an episode stopped there answers `metadata.stop_reason: wall_time`.

### Keeping the recorded history

Training on recorded tokens (token capture) needs each model call of an episode to continue the previous call as the
model wrote it. A context summary, a dropped turn and the one-time instruction of a truncation recovery turn each
change that history, so the next call matches no recorded call. To keep the history, a training config sets
`context_summarization_cutoff: null` and keeps `context_overflow_recovery` and `truncation_recovery` off, their
defaults. Long episodes then end at the context limit.

Two rewrites stay. An assistant turn with no parsed tool call goes back to the model without its `<tool_call>` and
`<function=` text; `strip_unparsed_tool_blocks: false` sends it back as the model wrote it. Reasoning that the model
server returns in its own field, not inline as `<think>`, is not sent back. The call after such a turn does not
continue it.

## Licensing

- **Code**: Apache License 2.0 (see repository `LICENSE`).
- **Dependencies**: `stirrup` (Apache 2.0). See `pyproject.toml` and the top-level `pyproject.toml` for full
  attribution.
