# nooa_thin_agent

A thin agent server that runs any NOOA agent in a NeMo Gym rollout. Gym owns the sandbox, the model server and its
capture, the task data, verification and deadlines. NOOA owns the episode: the agent server writes one payload, NOOA's
own worker (`nooa_bench.gym_worker`) runs the agent, and the agent server reads one result.

This is a spike, built next to `nooa_agent` for comparison. It is not on Gym main.

## Choosing the agent

The agent is configuration. `agent` is `module:Class` of a NOOA agent; `agent_kwargs` go to its constructor.

```yaml
agent: nooa_bench.gym:ShellAgent          # a plain NOOA agent with one shell tool
agent: nooa_atom.gym:AtomHarness          # Atom, one session per rollout
agent: nooa_bench.gym:BenchAgentHarness   # NOOA's BenchAgent
agent_kwargs: {turn_method: handle_batch}
```

An agent needs a constructor that takes `llm`, and an `async def solve(self, task: str)` method; to take a task's
images as well, `solve(self, task: str, attachments=None)`. The constructor also
receives `run_command` (a shell into the task workspace) and `workdir` when it names them.

- **`AtomHarness`** runs under Atom's benchmark policy when `agent_kwargs` carries `benchmark_policy`,
  `experimental_done_reflection` and `benchmark_allow_session_titles`. The policy receipt is written next to the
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
agent_kwargs: {turn_method: handle_batch}

# 2. A NOOA commit, a second repository at its own commit, and an agent in that repository.
nooa_source: {commit: 0123456789abcdef0123456789abcdef01234567}
agent_sources:
  - repository: https://github.com/example/my-agents
    commit: 89abcdef0123456789abcdef0123456789abcdef
    packages: [""]              # folders with a pyproject.toml to install; "" is the repository root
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
one the agent guesses at. The shipped config leaves all six keys mandatory (`???`), with the same names and meanings as
`nooa_agent`. Set them in the run's config or as
`++<instance>.responses_api_agents.nooa_thin_agent.<key>=<value>` overrides; every command that resolves the config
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
sandbox for the task workspace; for a run on one machine, configure Gym's local provider with the workspace as its
working directory.

Sampling settings (temperature, output limit, reasoning) are not agent settings on this path: they belong to the
policy model server.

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
- every task server is required: one that does not connect or start fails the rollout;
- a server the environment server also granted keeps its grant;
- `skills_dir` is named at the end of the task text ("Task skills are in ... Read the relevant SKILL.md files."),
  as `mini_swe_agent` does. NOOA has no loader for `SKILL.md` folders.

A declaration NOOA cannot be given refuses the seed with HTTP 422: no name, a name that cannot be an attribute or
that two servers would share, no address or command, an unknown transport, a `skills_dir` that is not an absolute
path. A file that cannot be read fails the seed, rather than run the task without its tools. Embedded mode does
not declare the capability: there NOOA runs in this server's process, and a task's command would run on this
host.

This needs a NOOA with labs-OO-Agents#774 in the sandbox: before it, NOOA's worker takes servers given by address
only, and Atom takes `streamable-http` only. With an older NOOA such a task fails at the start of the rollout
with the worker's refusal.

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
  - A model that thinks needs two settings, or every call becomes its own chain and the rollout is masked:
    `replay_reasoning: true` on this agent, so NOOA sends earlier thinking back, and a chat template that keeps
    it. Atom's cell outputs are user messages, and templates such as Nemotron 3.5's drop the thinking of every
    assistant turn before the last user message; for that template set
    `chat_template_kwargs: {truncate_history_thinking: false}` on the `vllm_model` server. Checked against a real
    vLLM server: 0 of 40 links held without the two settings, 25 of 25 with them.
  - A rollout that compacts its history is masked by Gym's local rebuild: after a collapse the next request no
    longer continues the call before it. Training through a collapse needs the framework-owned
    `source_history` mode.
- **Failures:** a run that ends on a refused model request reports `model_request_error` with the upstream status.
- **NOOA's own trace, for debugging:** with `artifacts_dir` set, a sandboxed rollout's trace files are copied to
  `<artifacts_dir>/<rollout_id>/traces/` (OTLP JSONL; ATIF with `artifact_atif: true`). A failed copy is recorded as
  the gap `trace_artifacts_unavailable` and does not fail the rollout.
  Set it for any run you may need to examine afterwards: without it nothing of NOOA's own records leaves the
  sandbox, and Gym destroys the sandbox when the task ends. One line in the run's config, under this agent:
  `artifacts_dir: /path/on/this/host/artifacts`.
- **Atom's session database:** `artifact_sessions: true` (with `artifacts_dir`, sandboxed mode) also keeps the
  agent's session records, as `<artifacts_dir>/<rollout_id>/sessions/`. It is for an agent whose constructor takes
  `sessions_dir`, as `nooa_atom.gym:AtomHarness` does. Without it Atom keeps the database in a temporary folder of
  the sandbox and removes it when the task ends.

## Setup

- Python 3.13.14 or later, and uv 0.13.4 or later.
- `uv sync --no-dev` in this directory builds the environment from `pyproject.toml` and `uv.lock`. The lock keeps
  fastapi 0.165.0 with OpenTelemetry 1.45.2; fastapi 0.165.1 with OpenTelemetry 1.46 fails at request time.
- A resources server that lives in another uv workspace needs its own `uv.toml`, because that workspace's
  `exclude-newer` setting breaks Gym's install.
- The worker this agent starts is NOOA's own (`nooa_bench.gym_worker`). The pin in `pyproject.toml` names the NOOA
  commit that carries it; today that is the head of NVIDIA-NeMo/labs-OO-Agents#754 (checkpoints after every model call, and the payload version), which is not merged; the worker itself (#742) is on NOOA's main branch.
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
.venv-host/bin/python -m pytest responses_api_agents/nooa_thin_agent/tests

# conformance, from the repository root; use a new output directory each time
.venv-host/bin/python -m scripts.run_harness_conformance --harness nooa_thin --gate-tier P1 --output <new dir>
NOOA_THIN_CONFORMANCE_AGENT=atom        ...   # Atom
NOOA_THIN_CONFORMANCE_AGENT=atom_tools  ...   # Atom with only the environment's HTTP tool
NOOA_THIN_CONFORMANCE_MODE=sandboxed    ...   # NOOA's worker in the task sandbox, under Gym's supervisor
```

Each of the three agents passes all nine scenarios at gate P1 in both modes (690 checks per run). In the suite the
sandbox is Gym's local provider, so sandboxed mode there uses the host's Python by default;
`NOOA_THIN_CONFORMANCE_RUNTIME=staged` makes the agent build and install NOOA's runtime instead.

## Not done yet

- A Harbor task's own MCP servers and skills: unit-tested here and in NOOA (a real stdio server through the
  worker and through Atom), not yet run on a Harbor task in a remote sandbox. A call the model's code makes to a
  task server is recorded as part of the Python cell that made it, not as a tool call of its own.

- Task images: 20 BabyVision tasks ran with Atom in remote sandboxes with the picture in every first model request
  (`benchmarks/babyvision_opencode_question_only/nooa_thin.yaml`). That run used a plain Python sandbox image and a
  hub model as judge, so its score is not comparable with the OpenCode pairing of that benchmark.
- The comparison against `nooa_agent` is 20 rollouts per side on ten Terminal-Bench 2.1 tasks; the full
  qualification has not been run.
- On Gym main the OpenSandbox provider denies outbound network by default. The Terminal-Bench verifiers install
  their tools from the network, so a run needs `sandbox.opensandbox.create.network_rule: inherit` or an allowed-hosts
  list until the benchmark's config provides one.
- The result file stores every request body, so it grows with the square of the rollout's length.
- Training capture has run against one real model (Nemotron 3.5 Lightning 30B on vLLM 0.26). Each other
  model's chat template has to be checked the same way before training on it.
