# nooa_agent

An agent server that runs any NOOA agent in a NeMo Gym rollout. Gym owns the sandbox, the model server and its
capture, the task data, verification and deadlines. NOOA owns the episode: the agent server writes one payload, NOOA's
own worker (`nooa_bench.gym_worker`) runs the agent, and the agent server reads one result.

The agent runs in agent sessions only: an environment server supplies the task and, for a benchmark, its sandbox.

| Config | What it defines |
| --- | --- |
| `configs/nooa_agent.yaml` | the `nooa_agent` instance with every setting, and `nooa_environment_server`, a `single_agent_turn` environment server for it |
| `configs/nooa_atom_agent.yaml` | `nooa_atom_agent`: the same agent server running Atom |
| `configs/nooa_sandboxed.yaml` | the `agent` instance for a benchmark whose environment server lends the task sandbox |

Benchmark configs, one per benchmark and agent:

| Benchmark | BenchAgent | Atom | Environment |
| --- | --- | --- | --- |
| Terminal-Bench 2.1 | `benchmarks/terminal_bench_2_1/nooa.yaml` | `atom.yaml` | Harbor environment server |
| Terminal-Bench 4 | `benchmarks/terminal_bench_4/bench_agent.yaml` | `nooa.yaml` | Harbor environment server |
| SWE-bench Pro | `benchmarks/swebench/pro/nooa.yaml` | `atom.yaml` | the benchmark's resources server |
| GDPval | `benchmarks/gdpval/nooa.yaml` | `atom.yaml` | the benchmark's resources server |
| OfficeQA Pro | `benchmarks/officeqa_pro/configs/nooa.yaml` | `atom.yaml` | the benchmark's resources server |
| BabyVision, question only | `benchmarks/babyvision_opencode_question_only/bench_agent.yaml` | `nooa.yaml` | the benchmark's resources server |

- On the Harbor environment server each task's own time limit, resources, MCP servers and skills come from its
  `task.toml`, as for every other harness there. `benchmarks/terminal_bench_2_1/nooa_legacy_agent.yaml` and
  `atom_legacy_agent.yaml` are the earlier Terminal-Bench 2.1 recipes on the resources server, where every task
  got the agent's `timeout` as its limit.
- An Atom config sets Atom under its benchmark policy. Where a `nooa.yaml` already ran Atom it keeps doing so,
  and the BenchAgent config beside it is `bench_agent.yaml`.
- Every one of these configs states the live-context policy in `agent_kwargs.render_config` (a snapshot every
  five turns), so a run does not depend on a default of NOOA or of an installation.

## Choosing the agent

The agent is configuration. `agent` is `module:Class` of a NOOA agent; `agent_kwargs` go to its constructor.

```yaml
agent: nooa_bench.gym:BenchAgentHarness   # NOOA's BenchAgent, the default
agent: nooa_bench.gym:ShellAgent          # a plain NOOA agent with one shell tool
agent: nooa_atom.gym:AtomHarness          # Atom, one session per rollout
agent_kwargs:                             # Atom needs all four; see configs/nooa_atom_agent.yaml
  turn_method: handle_batch
  benchmark_policy: no_reflection_no_titles_v1
  experimental_done_reflection: false
  benchmark_allow_session_titles: false
```

An agent needs a constructor that takes `llm`, and an `async def solve(self, task: str)` method; to take a task's
images as well, `solve(self, task: str, attachments=None)`. The constructor also
receives `run_command` (a shell into the task workspace) and `workdir` when it names them.

- **`AtomHarness`** runs only under Atom's benchmark policy: `agent_kwargs` must carry `benchmark_policy`,
  `experimental_done_reflection` and `benchmark_allow_session_titles`, as `configs/nooa_atom_agent.yaml` does.
  Without them the worker refuses to start and every rollout fails. The policy receipt is written next to the
  result.

- **The final text.** A NOOA task agent ends with a structured `TaskResult`, not a message. The rollout's last
  assistant message is that result's `value` (the exact output the task asked for), or its `report` when `value`
  is empty, so a verifier that grades the final text finds the answer. A plain agent's text answer is used as it is.

### Choosing the NOOA version and the agent's repository

By default the sandbox runs the NOOA this agent server has installed (the commit in `pyproject.toml`). A run can
name another commit, and a second repository that holds the agent. Sandboxed mode only.

```yaml
# 1. A NOOA commit, and an agent in it.
nooa_source: {commit: 0123456789abcdef0123456789abcdef01234567}   # repository: defaults to NOOA's
agent: nooa_atom.gym:AtomHarness
agent_kwargs:
  turn_method: handle_batch
  benchmark_policy: no_reflection_no_titles_v1
  experimental_done_reflection: false
  benchmark_allow_session_titles: false

# 2. A NOOA commit, a second repository at its own commit, and an agent in that repository.
nooa_source: {commit: 0123456789abcdef0123456789abcdef01234567}
agent_sources:
  - repository: https://github.com/example/my-agents
    commit: 89abcdef0123456789abcdef0123456789abcdef
    packages: {my-agents: ""}   # distribution name: folder with its pyproject.toml; "" is the repository root
    import_paths: [experiments]  # folders put on the import path as they are (loose files)
agent: my_agents.solver:Solver
```

- A commit is the full 40-character id. A branch or tag is refused: two runs of one config must run the same code.
- Gym builds the sandbox's Python environment for these commits on this host, once per set of commits, and
  installs it in each sandbox. The sandbox needs no network; this host must be able to fetch the repositories
  (for a private one, with this host's own Git credentials, never in the config).
- The dependencies of a chosen commit may differ from this server's, so they are not held to this server's
  versions. They are resolved when the environment is built. For a repeatable build give `runtime_constraints`
  (requirement lines, for example a `uv pip compile` lock).
- `import_paths` folders are fetched on this host and copied into the sandbox for each session. They go at the
  end of the import path: a module in them never replaces one of Python's or NOOA's.
- What must fit: the NOOA commit must hold NOOA's Gym worker (`nooa_bench.gym_worker`) and read payload version
  1; the second repository must work with that NOOA. A class that does not import fails the rollout at its
  start, with the worker's error in the failure, never as a score of 0.
- This server reads the worker's result with its own NOOA. Fields a newer worker adds are ignored; a result
  that lacks a field this server needs is refused with a message that says the versions do not fit.

## Policy model settings

The agent refuses to start unless the run declares the policy model: a run evaluates a model it has described, never
one the agent guesses at. `configs/nooa_agent.yaml` leaves all six keys mandatory (`???`). Set them in the run's
config or as `++<instance>.responses_api_agents.nooa_agent.<key>=<value>` overrides; every command that resolves the config
needs them, `gym eval prepare` included.

| Key | Meaning | On every model call |
| --- | --- | --- |
| `context_window` | served context window in tokens | NOOA's context planner budget; not sent |
| `max_output_tokens` | reply cap | sent, unless the benchmark request caps the reply itself |
| `temperature`, `top_p` | sampling | sent, unless the benchmark request sets them |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high` or `max` | sent as `reasoning.effort`, unless the request sets `reasoning`; `none` sends nothing |
| `media_inputs` | media the model accepts: `image`, `pdf`; `[]` is text only | NOOA replaces other media with a short note |

### Images

- **An image the agent looks at itself** (Atom's `show()`) reaches the model as an `input_image` part when
  `media_inputs` lists `image`; otherwise NOOA replaces it with a short note.
- **An image in the task's own user message** is decoded with Gym's shared helper
  (`nemo_gym.core.split_text_and_media`), written into the sandbox (`stage_media`) and handed to NOOA's worker, which
  passes it to the agent's entry point as an `attachments` argument. The model sees it in the first request, with
  the task: the shell agent attaches it to its first message, Atom's harnesses place it just before the task.
- **Refused with a 422, never dropped:** an image when the run does not declare `image` in `media_inputs`; a remote
  URL or file id (only inline base64 data is taken, as for every Gym harness); media in a system or developer
  message; data that is not PNG, JPEG, GIF or WebP. An agent class whose entry point has no `attachments`
  parameter fails the rollout for a task with images.
- Audio, video and documents in the task are not supported.

## Execution modes

| Mode | Where NOOA runs | Shell commands |
|---|---|---|
| `embedded` | In the agent server's process | Through Gym's sandbox `exec` |
| `sandboxed` | In the task sandbox, as `python -m nooa_bench.gym_worker` on NOOA's private runtime | Locally in the sandbox |

Embedded mode is for an agent that takes this server's shell (`ShellAgent`). An agent with a shell of its own
(Atom, BenchAgent) would run the model's commands in this server's process, on this host, and never touch the
sandbox. NOOA refuses that combination. `embedded_local_shell: true` lifts the refusal; set it only where this host
is the place the task may act in, as in the conformance suite, whose sandbox is the host. Run Atom and BenchAgent in
`sandboxed` mode, the default.

Both modes build the same payload and run the same NOOA code (`nooa_bench.gym_worker.run_payload`). Both need a
sandbox for the task workspace: the one the environment server lends, or one the agent creates through
`sandbox_provider` (with `sandbox_config`). A sandbox the agent creates takes the sandbox provider's network rule
unless `network_access` restricts it: `model_only` allows the model server's host and nothing else,
`model_and_tools` also the hosts of the tool grants. The agent copies its runtime into the sandbox, so a restricted
sandbox needs no network to start. The rule is fixed when a sandbox is created: a seed that lends a sandbox is
refused with HTTP 422 unless `network_access` is `inherit`, and so is a restriction the provider cannot enforce.
For a run on one machine, configure Gym's local provider with the workspace as its working directory.

The sampling settings (`temperature`, `top_p`, `max_output_tokens`, `reasoning_effort`) are agent settings, listed
under [Policy model settings](#policy-model-settings). The agent sends them on every model call unless the
benchmark request sets its own.

In sandboxed mode Gym's shared `SandboxPythonRuntime` builds the runtime on the agent server host for the sandbox's
architecture and C library, and installs it at seed: a pinned CPython plus the NOOA packages this server runs. The
sandbox needs no network and no Python of its own. Set `runtime_python` to use an interpreter that is already there.
The build ignores uv workspace sources (`UV_NO_SOURCES=1`), so a NOOA installed from a local checkout is
copied into the runtime and not linked back to the checkout, which a remote sandbox cannot see.
The cache key of a runtime built from a local checkout includes the checkout's commit and uncommitted changes,
so an edit to NOOA builds a new runtime.
Built on an aarch64 host for x86_64 glibc and x86_64 musl in about 30 seconds each. aarch64 musl does not build:
`tree-sitter-typescript`, which `nooa-cli[ast]` needs, publishes no wheel for it.

## Environment tools

A resources server's tools reach the agent as direct HTTP tool grants. The worker turns them into one NOOA skill, a
method per tool:

- a tool-calling agent such as `ShellAgent` gets them as function tools;
- a code-writing agent such as Atom calls them from its cells: `await self.task_tools.<tool>(...)`. The skill is
  registered in Atom's Skills as `task_tools` and is active from the first turn. `agent_kwargs` chooses how the
  model learns its API:
  - `task_tools_presentation: prefix` (default): a `task_tools` context block lists each tool's signature and
    description in every prompt.
  - `task_tools_presentation: index`: one line in every prompt names the skill and its tools and says how to read
    the API.
  - `task_tools_presentation: skill`: the prompt only names `task_tools` among the active skills; the agent reads
    the API with `self.skills.doc('task_tools')`.
  - `task_tools_presentation: deferred`: the skill is not active and not named. The prompt says that the task
    provides tools and that `self.skills.search(...)` finds them.

The tool schemas come from the task row's `responses_create_params.tools`. The agent accepts at most one direct HTTP
tool grant per rollout, so the tools must come from one resources server, and the environment server needs
`resources_tool_transports: ["direct_http"]`.

Under Atom's benchmark policy the receipt names the tools. A tool that cannot be bound is refused, never dropped.

### MCP servers

An MCP server granted to the rollout (an `mcp` tool access, for example a Harbor task's
`[[environment.mcp_servers]]` with `task_mcp_grants` on) reaches the agent under the server's own name, because a
task's instructions refer to its servers by name:

- Atom connects it through its own MCP support and calls it as `await self.<server>.<tool>(...)`.
- Any other NOOA agent gets it as `agent.<server>`, and a tool-calling agent such as `ShellAgent` also gets each
  tool as the function `mcp__<server>__<tool>`, the name Claude Code and Codex give an MCP tool.

A `-` in the name is read as `_`. A name that cannot be an attribute, two names that would be the same attribute,
and a name the agent already uses are refused, not renamed. A required server that does not connect fails the
rollout; an optional one is left out with a warning. Only streamable-HTTP servers can be granted, which is Gym's
rule.

### A Harbor task's own MCP servers and skills

A Harbor task can declare `[[environment.mcp_servers]]` and `skills_dir`. The `harbor` environment server leaves
them in `/tmp/.nemo-gym/task.json` in the sandbox. In sandboxed mode this agent declares
`supports_task_tool_context`, reads that file at seed, and hands the task's servers to NOOA's worker with the
grants, under the same naming rules:

- a server given by address (`sse` or `streamable-http`) is connected from inside the sandbox;
- a `stdio` server is started by the worker as the task's command, inside the sandbox;
- `task_mcp_transports` lists the transports the NOOA worker of the run accepts, by default all three. A task
  that declares another is refused at seed with HTTP 422. A run that names an earlier NOOA (`nooa_source`),
  which takes `streamable-http` only, sets it to `[streamable-http]`;
- every task server is required: one that does not connect or start fails the rollout;
- a server the environment server also granted keeps its grant;
- `skills_dir`, and anything else the file holds, is not read here. The whole object goes to NOOA's worker as
  `task_context`; see [Task information](#task-information).

A server declaration NOOA cannot be given refuses the seed with HTTP 422: no name, a name that cannot be an
attribute or that two servers would share, no address or command, an unknown transport or one that is not in
`task_mcp_transports`. A file that cannot be read fails the seed, rather than run the task without its tools. Embedded mode does
not declare the capability: there NOOA runs in this server's process, and a task's command would run on this
host.

This needs a NOOA with labs-OO-Agents#774 in the sandbox: before it, NOOA's worker takes servers given by address
only, and Atom takes `streamable-http` only. With an older NOOA such a task fails at the start of the rollout
with the worker's refusal.

## Task information

Two things about a task reach NOOA's worker whole and unread, so that a new use of them needs a change in NOOA
only:

- `task_context`: what the environment server left about the task in the sandbox, the object in
  `/tmp/.nemo-gym/task.json`. A `harbor` environment server writes the task's `mcp_servers` and `skills_dir`
  there. Sandboxed mode with a lent sandbox only.
- `task_metadata`: the task row's own `metadata`.

This agent checks only that the file can be read and holds a JSON object. What a field means for the agent, and
whether its value is usable, is the worker's to decide: it refuses what it cannot honour at the start of the
rollout. The one part read here is `mcp_servers`, because the task's servers are merged with the servers the
environment server granted, which only Gym knows.

NOOA's worker hands these to the agent's constructor by argument name: `skills_dir` (the task's folder of
skills), `task_metadata` and `task_context`. An agent class takes what it names; `BenchAgentHarness` and
`AtomHarness` take `skills_dir`. The worker's result says what it handed over (`runtime.task_information`).

One check is made here, on the result of a task that brought a skills folder. The result must name
`skills_dir` among what the worker handed over (`runtime.task_information`), and it must hold the agent's own
record of at least one skill it bound (`runtime.task_skill_bindings`). A NOOA from before this hand-over ignores
the folder; that it accepted the payload is no evidence that the skills were delivered, and its result would be
a normal episode of a task that ran without them. Such a run fails with a message that says what is missing.

## What Gym gets back

- **Model calls:** every call goes to Gym's model server with the rollout's session header, so Gym's capture is the
  record. The response carries the root agent's last completed response id.
- **Tool calls:** one observation per tool call or code cell. A cell's output is the result the model was shown.
- **Context compaction:** one `ContextCompactionObservation` per collapse of an agent's history: a summarizer's
  (linked to its helper model call, which is not a policy turn), the agent's own `self.events.collapse()`, or a runtime
  policy.
- **Training tokens:** with `token_id_capture: true` on this agent and capture enabled for the run, every policy
  call goes to the model server under the rollout's training prefix, and the agent returns its output without
  token ids, so Gym rebuilds the verified chain of calls from its own records. Checked by
  `tests/test_training_capture.py` against a fake engine behind the real `vllm_model` server: one chain,
  delivered whole, in both modes.
  - A model that thinks needs two things, or every call becomes its own chain and the rollout is masked:
    `replay_reasoning` on this agent (the default), so NOOA sends earlier thinking back, and a chat template
    that keeps it. Atom's cell outputs are user messages, and templates such as Nemotron 3.5's drop the thinking of every
    assistant turn before the last user message; for that template set
    `chat_template_kwargs: {truncate_history_thinking: false}` on the `vllm_model` server. Checked against a real
    vLLM server: 0 of 40 links held without the two settings, 25 of 25 with them.
  - A rollout that compacts its history is masked by Gym's local rebuild: after a collapse the next request no
    longer continues the call before it. Training through a collapse needs the framework-owned
    `source_history` mode.
- **Response status:** `completed` when the agent finished. `incomplete`, which Gym grades as an unfinished
  attempt, for the stops `policy_budget_exceeded`, `max_output_tokens_exceeded`, `max_iterations_exceeded`,
  `loop_detected`, `retry_limit_exceeded`, `text_only_limit_exceeded` (the model kept replying in plain text
  without a tool call), `result_validation_limit_exceeded` (its returned result kept failing validation) and
  `timeout_exceeded`. An incomplete response names the limit that
  ended it as its outcome: `agent_timeout`, `model_output_limit` or `agent_limit`. `failed` for every other
  stop.
- **Failures:** a run that ends on a refused model request reports `model_request_error` with the upstream status.
  Every other failed run states the outcome `unknown`, so Gym does not grade it: an error the agent raised, a
  result the benchmark policy refused, a call to one of the task's tools that failed on the resources server's
  side (a 5xx answer or no answer; the model's code may have caught it and carried on), or a worker that ended
  without a final result (it was killed without
  warning; its last checkpoint keeps the records). A worker stopped at its time budget is `incomplete` and graded.
- **Closing:** a sandboxed session's close stops the worker's process group. An embedded activation is a task of
  this server; while it has not ended `close_timeout` seconds after it was cancelled, the close answers HTTP 503,
  keeps the session and the sandbox, and succeeds on a retry once the task has ended.
- **NOOA's own trace, for debugging:** a sandboxed rollout's trace files are copied to
  `<artifacts_dir>/<rollout_id>/traces/` (OTLP JSONL, which `artifact_trace_jsonl: false` turns off; ATIF with
  `artifact_atif: true`). `artifacts_dir` is a directory on the agent server host and defaults to `nooa-artifacts`.
  A failed copy is recorded as the gap `trace_artifacts_unavailable` and does not fail the rollout.
  With `artifacts_dir: null` nothing of NOOA's own records leaves the sandbox, and Gym destroys the sandbox when
  the task ends.
- **Atom's session database:** `artifact_sessions: true` (with `artifacts_dir`, sandboxed mode; set in
  `configs/nooa_atom_agent.yaml` and in every Atom benchmark config) also keeps the
  agent's session records, as `<artifacts_dir>/<rollout_id>/sessions/`. It is for an agent whose constructor takes
  `sessions_dir`, as `nooa_atom.gym:AtomHarness` does. Without it Atom keeps the database in a temporary folder of
  the sandbox and removes it when the task ends.

## Task input

The agent takes one task: the request's instructions, its system and developer messages, and its user messages, with
the system and developer messages before the first user message. Input that carries earlier assistant turns or tool
items is refused with HTTP 422: the agent does not continue an earlier conversation.

## Other settings

Every setting is a key of `NOOAAgentConfig` in `app.py`. A setting the agent does not know is refused when the
server starts.

| Setting | Default | Meaning |
| --- | --- | --- |
| `agent` | `nooa_bench.gym:BenchAgentHarness` | the NOOA agent class |
| `agent_kwargs` | `{}` | extra constructor arguments for it |
| `execution_mode` | `sandboxed` | where NOOA runs |
| `embedded_local_shell` | `false` | embedded mode: allow an agent with a shell of its own |
| `timeout` | `21420` | the agent's time for one task, in seconds; a task's own `agent_timeout_sec` can shorten it |
| `close_timeout` | `30` | seconds to stop the worker and collect its result and trace |
| `shell_timeout_seconds` | `180` | time limit of one shell command |
| `max_policy_calls` | `null` | limit of policy model calls in one rollout; `null` is no limit |
| `model_call_timeout` | `null` | seconds the worker waits for one model reply; `null` is the task's time budget, so a reply that is still being generated is not cut and asked for again |
| `model_call_retries` | `3` | how often the worker sends a model request again after a timeout, a lost connection or a 5xx, so a transient server error does not end the rollout. A rate limit is always waited out. `0` leaves every re-send to the model server |
| `replay_reasoning` | `true` | send earlier reasoning back to the policy model, as the earlier `nooa_agent` did; training needs it |
| `runtime_python` | `null` | an interpreter in the sandbox that already has NOOA; `null` builds and installs the runtime |
| `nooa_source`, `agent_sources`, `runtime_constraints` | none | see [Choosing the NOOA version and the agent's repository](#choosing-the-nooa-version-and-the-agents-repository) |
| `artifacts_dir` | `nooa-artifacts` | host directory for NOOA's own records |
| `artifact_trace_jsonl`, `artifact_atif`, `artifact_sessions` | `true`, `false`, `false` | which records are kept there |
| `sandbox_provider`, `sandbox_config` | none | the sandbox the agent creates when the environment server lends none |
| `network_access` | `inherit` | outbound network of a sandbox the agent creates: `inherit`, `model_only` or `model_and_tools` |
| `task_mcp_transports` | `[streamable-http, sse, stdio]` | transports of a Harbor task's own MCP servers that the NOOA worker of this run accepts |

## Moving from the earlier nooa_agent settings

A config that still sets one of the earlier settings is refused when the server starts, with a message that names
the replacement.

| Earlier setting | Now |
| --- | --- |
| `nooa.agent_class` | `agent` |
| `nooa.init_kwargs` | `agent_kwargs` |
| `nooa.execution_mode` | `execution_mode`, at the top level; the default is `sandboxed` (was `embedded`) |
| `nooa.invocation_adapter` | none: the agent class's `solve(task)` is called |
| `sandbox_runner_timeout_seconds` | `timeout` |
| `runtime_wheelhouse`, `runtime_wheelhouse_musl`, `runtime_wheelhouse_required` | remove: the agent server builds the runtime on its host and copies it into the sandbox |

Other differences:

- The offline runtime bundle, its builder and the `NOOA_SWE_RUNTIME_WHEELHOUSE` variable no longer exist.
- Embedded mode needs a sandbox, and refuses an agent with a shell of its own unless `embedded_local_shell: true`.
- The agent's Python calls a granted Gym tool as `await self.task_tools.<tool>(...)` (was `await self.<tool>(...)`).
- `media_inputs` takes `image` and `pdf` only.
- Input with earlier assistant or tool turns is refused; see [Task input](#task-input).

## Setup

- Python 3.13.14 or later, and uv 0.13.4 or later.
- `uv sync --no-dev` in this directory builds the environment from `pyproject.toml` and `uv.lock`. The lock keeps
  fastapi 0.165.0 with OpenTelemetry 1.45.2; fastapi 0.165.1 with OpenTelemetry 1.46 fails at request time.
- A resources server that lives in another uv workspace needs its own `uv.toml`, because that workspace's
  `exclude-newer` setting breaks Gym's install.
- The worker this agent starts is NOOA's own (`nooa_bench.gym_worker`). The pin in `pyproject.toml` names the NOOA
  commit that carries it, a commit of NOOA's main branch. The stops `text_only_limit_exceeded` and
  `result_validation_limit_exceeded`, the `model_call_*` settings and the report of a failed task tool need the
  worker of NVIDIA-NeMo/labs-OO-Agents#824 or later; a run that names an earlier NOOA (`nooa_source`) gets none
  of them.
- To develop against a local NOOA checkout, install all four NOOA packages from that one checkout over the pinned
  ones, in `.venv-host` and in the environment Gym builds for the server (`.venv`): a runtime cannot mix a `nooa`
  pinned to a commit with a local `nooa-bench`.

  ```bash
  uv pip install --python .venv-host/bin/python --no-deps -e <labs-OO-Agents> \
      -e <labs-OO-Agents>/packages/nooa-cli -e <labs-OO-Agents>/packages/nooa-bench \
      -e <labs-OO-Agents>/packages/nooa-atom
  ```

## Checks

```bash
# unit tests (test_budget_stop.py runs the worker under Gym's real process supervisor; Linux only, about 90 s)
.venv-host/bin/python -m pytest responses_api_agents/nooa_agent/tests

# conformance, from the repository root; use a new output directory each time
.venv-host/bin/python -m scripts.run_harness_conformance --harness nooa --gate-tier P1 --output <new dir>
NOOA_CONFORMANCE_AGENT=atom        ...   # Atom
NOOA_CONFORMANCE_AGENT=atom_tools  ...   # Atom with only the environment's HTTP tool
NOOA_CONFORMANCE_MODE=sandboxed    ...   # NOOA's worker in the task sandbox, under Gym's supervisor
```

Without these variables the suite runs `nooa_bench.gym:ShellAgent` in embedded mode. In the suite the
sandbox is Gym's local provider, so sandboxed mode there uses the host's Python by default;
`NOOA_CONFORMANCE_RUNTIME=staged` makes the agent build and install NOOA's runtime instead.
`NOOA_CONFORMANCE_ARTIFACTS=<dir>` collects NOOA's own trace of each sandboxed rollout there.

Result recorded while this code was developed: each of the three agents passed all nine scenarios at gate P1 in
both modes (690 checks per run).

## Not done yet

- A Harbor task's own MCP servers and skills: unit-tested here and in NOOA (a real stdio server through the
  worker and through Atom), not yet run on a Harbor task in a remote sandbox. A call the model's code makes to a
  task server is recorded as part of the Python cell that made it, not as a tool call of its own.

- Task images: 20 BabyVision tasks ran with Atom in remote sandboxes with the picture in every first model request
  (`benchmarks/babyvision_opencode_question_only/nooa.yaml`). That run used a plain Python sandbox image and a
  hub model as judge, so its score is not comparable with the OpenCode pairing of that benchmark.
- This code has run 20 rollouts on ten Terminal-Bench 2.1 tasks. The full qualification on the benchmark configs
  has not been run.
- On Gym main the OpenSandbox provider denies outbound network by default. The Terminal-Bench verifiers install
  their tools from the network, so a run needs `sandbox.opensandbox.create.network_rule: inherit` or an allowed-hosts
  list until the benchmark's config provides one.
- The result file stores every request body, so it grows with the square of the rollout's length.
- Training capture has run against one real model (Nemotron 3.5 Lightning 30B on vLLM 0.26). Each other
  model's chat template has to be checked the same way before training on it.
