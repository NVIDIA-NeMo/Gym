# NOOA Agent

The NOOA agent adapter provides typed configuration for constructing NOOA agents and invoking them through
asynchronous Python adapters that receive validated NeMo Gym Responses requests.

## Default agent and installation

The reusable `configs/nooa_agent.yaml` configuration runs `nooa_bench.bench_agent:BenchAgent` with
`responses_api_agents.nooa_agent.bench_agent_adapter:invoke_bench_agent`. The adapter passes the task prompt to
BenchAgent and preserves its structured result. Set `nooa.agent_class` and `nooa.invocation_adapter` together
when selecting another agent.

Install the agent's requirements from its directory:

```bash
cd responses_api_agents/nooa_agent
uv sync --locked
```

The requirements pin all three NOOA packages: `nooa`, `nooa-cli`, and `nooa-bench`. The CLI supplies executor
support, and the benchmark package supplies the default BenchAgent. Gym's server installation uses this same
requirements file.

## Embedded CodeAct scope

Embedded CodeAct persists for the duration of one invocation. `execute_python` is not computation-only: it can
read and modify files, start processes, use the network, and change other node state. Embedded mode provides no
sandbox protection. Only injected resource methods are Gym/verifier-observable and authoritative; direct CodeAct
side effects belong to NOOA and are not reliably visible to verification or replay. The trajectory distinguishes
the outer `execute_python` call from nested resource calls.

## Atom

Atom (`nooa_atom.gym:AtomHarness`, installed from the same NOOA revision) runs through this adapter in place of the
bench agent. Three settings on the agent instance select it: the agent class, the invocation adapter
(`atom_adapter.invoke_atom`, which hands the latest user message to Atom's session and returns its `TaskResult`), and
Atom's root turn method, `handle_batch` (one agent, unattended) or `handle_orchestrate` (the root may delegate to child
sessions). `configs/nooa_atom_agent.yaml` sets the three on an agent instance, and `benchmarks/<bench>/atom.yaml`
(Terminal-Bench 2.1, SWE-bench Pro) applies them to that benchmark's NOOA binding, so a run is one config:

```bash
gym eval run --config benchmarks/terminal_bench_2_1/atom.yaml \
  ++agent.responses_api_agents.nooa_agent.context_window=1048576 \
  ++agent.responses_api_agents.nooa_agent.max_output_tokens=131072 \
  ++agent.responses_api_agents.nooa_agent.temperature=1.0 \
  ++agent.responses_api_agents.nooa_agent.top_p=0.95 \
  ++agent.responses_api_agents.nooa_agent.reasoning_effort=none \
  '++agent.responses_api_agents.nooa_agent.media_inputs=[]'
  # optional: ++agent.responses_api_agents.nooa_agent.nooa.init_kwargs.render_config.live_context.kind=dynamic
```

The six `++agent...` overrides describe the policy model (see [Policy model settings](#policy-model-settings)); the
values shown are GLM 5.3's. The same three Atom settings as command-line overrides, on a binding whose agent instance
is named `agent`:

```bash
gym eval run --config benchmarks/terminal_bench_2_1/nooa.yaml \
  ++agent.responses_api_agents.nooa_agent.nooa.agent_class=nooa_atom.gym:AtomHarness \
  ++agent.responses_api_agents.nooa_agent.nooa.invocation_adapter=responses_api_agents.nooa_agent.atom_adapter:invoke_atom \
  ++agent.responses_api_agents.nooa_agent.nooa.init_kwargs.turn_method=handle_batch \
  <the six policy model settings as above>
  # optional: ++agent.responses_api_agents.nooa_agent.nooa.init_kwargs.render_config.live_context.kind=dynamic
```

Atom's session wraps a strategy failure in `TurnFailedError`; the adapter re-raises the wrapped error so the runner's
termination policy sees the same CodeAct stops and model rejections it sees from any other NOOA agent. Gym resource
tools are bound on the harness class, not on Atom's session agent.

The response ID names the last served model response from the root agent. A later child or summary call does not
replace it. Responses contain the captured model actions only. Atom's structured Python return is retained
internally and is not appended as an assistant message. Text verifiers therefore receive model output, not the
structured return value; a pairing that requires that return value is not supported by this adapter.

NOOA at or above the pinned revision records live context (`<context>`: to-do list, locals, workspace state) as
`LiveContextSnapshot` events in the message history when `RenderConfig.live_context` is `append` (NOOA's default:
a snapshot every 5 turns, only when the content changed). Each model request is then a prefix-extension of the one
before it, so token capture links consecutive calls without any bridge-side replay of earlier requests. The policy is
set per run on the NOOA agent, for `AtomHarness` and `BenchAgent` alike:

```bash
++agent.responses_api_agents.nooa_agent.nooa.init_kwargs.render_config.live_context.kind=dynamic|off|append
++agent.responses_api_agents.nooa_agent.nooa.init_kwargs.render_config.live_context.every_n_turns=5
```

`dynamic` regenerates the context block on every call (NOOA's behaviour before this pin; each request rewrites the
prompt suffix), `off` sends none, and `append` records it in history as above. Evaluations that are compared with
earlier `dynamic` runs set `dynamic` explicitly. Benchmark `instructions` and leading system/developer text precede
NOOA's own prompt on every model request, including wrapper and child calls. Atom's `solve()` receives the user task
separately. Non-text system/developer instructions are rejected explicitly.

## Benchmark policy

The Atom benchmark configs (`benchmarks/<bench>/atom.yaml`) run Atom under NOOA's benchmark policy
`no_reflection_no_titles_v1`: their `init_kwargs` set `benchmark_policy: no_reflection_no_titles_v1`,
`experimental_done_reflection: false` and `benchmark_allow_session_titles: false`. Atom's harness then binds a policy
guard to Gym's model client (`GymResponsesLLM.bind_episode_policy`). The guard refuses done-reflection, session-title
generation and session renames: a refused model call is never sent to the model server and is not charged to the
policy-call budget, and the guard also checks each request just before it is sent.

The runner owns the guard's receipt file: it writes a fresh JSON file per rollout,
`<artifacts_dir>/embedded/<rollout_id>-<id>.atom-policy.json` for embedded runs, or a new temporary directory
when there is no trace directory (sandboxed runs today). A configured `init_kwargs.benchmark_policy_path` is refused.
After the invocation the runner reads the final receipt and logs its verdict and path at INFO. An embedded run keeps
the receipt under `artifacts_dir`; a sandboxed run keeps it only until the sandbox closes and does not export the
receipt to the agent server. A missing receipt or any verdict other than `pass` fails an otherwise successful rollout,
naming the violation codes (for example `Atom benchmark policy verdict 'fail': reflection`). A rollout that already failed or
stopped keeps its own cause.

Workspace trust is on by default under the policy: the benchmark chose the workspace, and the home folder and `/`
are never trusted. This default and the receipt's `inputs` field come from NOOA PR #716, included in the current pin.

## Policy model settings

The agent server declares the policy model as NOOA must know it, and refuses to start without every value: a run
evaluates a model it has described, never one the adapter guesses at. The shipped configs leave these keys mandatory
(`???`), so a benchmark config, an Eval Factory fragment or `++agent.responses_api_agents.nooa_agent.<key>=<value>`
overrides must set them before the config resolves. Every command that resolves the config needs them, not only
`gym eval run`: `gym eval prepare` and `gym eval plan` refuse the same unset values, so a submitted job passes the
six overrides to its prepare step as well.

| Key | Meaning | On every model call |
| --- | --- | --- |
| `context_window` | served context window in tokens | NOOA's context planner budget |
| `max_output_tokens` | reply cap | `max_output_tokens`, unless the benchmark request caps the reply itself |
| `temperature`, `top_p` | sampling | sent unless the benchmark request sets them |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high` or `max` | `reasoning.effort`, unless the request sets `reasoning`; `none` sends nothing |
| `media_inputs` | media the model accepts: `image`, `audio`, `video`, `pdf`; `[]` is text only | media the model does not accept is replaced with NOOA's short note before the request is built |

A benchmark's own `responses_create_params` (temperature, top_p, max_output_tokens, reasoning) win over the declared
values, so Gym's run settings keep their meaning. For GLM 5.3 served by vLLM that is, for example,
`context_window: 1048576`, `max_output_tokens: 131072`, `temperature: 1.0`, `top_p: 0.95`, `reasoning_effort: none`
(thinking is set on the model server) and `media_inputs: []`.

## Sandboxed execution

`nooa.execution_mode: sandboxed` borrows the task sandbox supplied by Resources when present. Otherwise it creates a
sandbox using `sandbox_provider` and `sandbox_config` (including the task image); absent either a borrowed sandbox or
a configured provider, seeding fails before inference. NOOA closes its worker and disconnects from borrowed sandboxes;
Resources owns their teardown. NOOA stops its own sandboxes, including after failed or cancelled runtime setup.

`network_access` controls agent-owned sandboxes: `inherit` keeps provider defaults, `model_only` allows the model
host, and `model_and_tools` also allows the tool hosts of direct HTTP grants. Restricted modes require an offline runtime bundle
and a provider that enforces network policies. Required tool grants blocked by `model_only`, conflicting explicit
network policies, unsupported providers and restricted settings on borrowed sandboxes are rejected before creation.

NOOA accepts at most one direct HTTP tool grant. Required MCP grants are rejected; optional MCP grants are
ignored, so an optional direct HTTP alternative still works. Atom pairings that require MCP tools are unsupported.
MCP support is deferred until both the generic NOOA and Atom paths can use NeMo Gym's shared aiohttp transport.
No HTTPX transport exception is introduced. Existing MCP support in other NeMo Gym harnesses is unchanged.

When `runtime_wheelhouse` is supplied, its wheels, Python archive, source identity and platform define the worker
runtime. The controller uses the bundle directly and needs neither Git nor a checkout. It validates the bundle's
existing platform, glibc and artifact digests and keeps the source-plus-wheel identity in the runtime path. Supplying
a bundle does not update its worker code from the controller: prepare a new bundle to adopt worker source changes.

Without a supplied bundle, the runtime packages the launching Gym checkout with its unchanged root `pyproject.toml`
and full core dependency set. Tracked package source and assets are copied with their current contents; untracked
files, Git metadata and caches are excluded. This source-building path still requires Git and a checkout. Both paths
install into NOOA's private Python, leaving the task's Python environment unchanged.
Agent and resource sessions use Gym's existing `single_agent_turn` environment. Agent close returns the evidence and final
Resources cookies before verification; Resources closes its sandbox afterward.

`sandbox_runner_timeout_seconds` sets a finite worker ceiling (default: 21420 seconds). Request metadata
`agent_timeout_sec` can shorten that ceiling. This is separate from the environment's episode timeout;
a longer episode timeout does not extend the worker ceiling. The default worker ceiling is below the
default 21600-second episode timeout. The episode budget covers seeding, runtime installation, agent execution,
agent close, and verification, while the worker ceiling starts after seeding. The episode deadline can therefore
fire first. Final cleanup runs after the episode deadline under its own `cleanup_timeout_seconds` budget per callback.
`session_close_timeout_seconds` budgets each cleanup/capture phase and the remaining activation join
(default: 30 seconds per phase). Both settings must be positive and finite.

See [NOOA sessions and SWE-bench Pro](../../fern/versions/latest/pages/evaluation-tutorials/nooa-swe-bench-pro.mdx)
for setup, recipes, service lifecycle and observation limits.

Borrowed mode requires a provider supporting `AsyncSandbox.connect`. The Gym model server address must be reachable from inside
the task sandbox: configure `use_absolute_ip` / `default_host` for the deployment instead of a controller-only
loopback address. Harbor runs (`gym eval run <target> --agent <name>`) set `use_absolute_ip` for the model server
automatically, so this applies only outside Harbor. Runtime packaging runs in a thread so seeding does not block
other agent requests.

A Harbor task can declare tools of its own: `[[environment.mcp_servers]]` and `skills_dir`, which the `harbor`
environment server leaves in `/tmp/.nemo-gym/task.json` in the borrowed sandbox. A sandboxed session reads that file
at seed and declares `supports_task_tool_context`, so the environment server gives it such a task. The worker connects
to each MCP server of the task once to list its tools (a `url` server over streamable HTTP, or SSE when the task says
so; a `stdio` server started in the sandbox) and puts them on the agent as one tool object per server, under the
server's name as a Python identifier (`self.playwright.browser_navigate(...)`). A server that does not answer fails
the run as a dependency outage. A `stdio` server whose command is not in the sandbox can never answer: the request is
refused with HTTP 422, which an environment server does not retry, and the reply's failure report names the refusal
(boundary `harness`, stage `agent`, operation `harness.setup`). NOOA's own MCP client opens a session for every tool
call; the task's tools keep one session from the first call to the end of the run, so a server that holds state per
session, such as a browser, keeps it. Each call the model's code makes to a task server is saved in the response and
the trajectory as a tool call of its own, named `<attribute>.<tool>`, after the cell that made it. NOOA has no loader
for `SKILL.md` folders, so `skills_dir` is named in a `task_skills` context block of the prompt. A declaration NOOA
cannot be given (a server without a name or endpoint, a name that is not a free agent attribute, a relative
`skills_dir`) refuses the seed, and a file that cannot be read fails it, rather than run the task without its tools.
The seed checks the agent class; a field the agent's constructor assigns under a server's name is found on the
instance, before the model is called, and refuses the request the same way: HTTP 422 with the `harness.setup`
failure, whose reason names the field. Embedded mode does not declare the capability.

Close raises if the worker stop is unconfirmed or the remaining activation cannot be joined within its budget;
the session stays available for a close retry. The bounded join also applies to embedded mode. An activation
interrupted by session close returns HTTP 409 to a caller whose request was not itself cancelled.

### NOOA trace files

Every rollout keeps a NOOA trace: the worker routes NOOA's OpenTelemetry spans and message journal to one JSONL
file per NOOA session (an Atom root and its children are separate sessions) and joins them into `traces.jsonl`
beside `result.json` before the result is published. The runner copies that file to
`<artifacts_dir>/<rollout_id>/traces.jsonl` on the agent server host (`artifacts_dir` defaults to
`nooa-artifacts/`, gitignored). The journal records, for each model call, the exact messages sent and the reply
received as content-addressed blocks, plus the Gym response id, so any call in the rollout record can be
reconstructed from the trace of the rollout named by its `rollout_id`; `nooa import-traces` loads the file into
NOOA's viewer as is. Gym's rollout record remains the evidence that grading, export and training use. A worker
that dies before flushing leaves no file: the rollout is collected as usual and its observations carry a
`trace_unavailable` gap. Embedded runs enable the same exporter once in the agent server process and write under
`<artifacts_dir>/embedded/`.


## Sandbox worker supervision

`sandbox_runner_timeout_seconds` bounds the worker execution budget; task metadata can shorten it. Exhausting that
budget ends the rollout where it stands: the last checkpoint is returned as an `incomplete` response with termination
reason `timeout_exceeded`, and the benchmark grades it (Terminal-Bench scores it as a miss). It is never retried as a
model or provider outage. A worker that leaves no checkpoint at all raises a terminal `agent_timeout` failure instead,
which Gym records without retrying.

A worker that ran and then ended in a failure of its own is returned as a `failed` response that carries the cause
`agent_run_error`, and the environment's `agent_outcome_policy` decides whether the task is graded, run again or
failed. This covers a worker that was killed (an exit code above 128), one that exited unsuccessfully after saving
work, and one that published its own error, other than a dependency outage, after saving work. The shared policy
fails `agent_run_error` without grading or repeating it; a deployment maps it to `verify` or `retry` in
`agent_outcome_policy.by_failure_kind`. Each reply that carries such a response forwards one failure event for it
(boundary `harness`, stage `agent`, operation `harness.run`), with the same ID on a repeated request. A worker that
ended on its own without saved work may never have started its task and stays an error. A result file the sandbox
provider reports as not found, beside a checkpoint it serves, is a missing result, so the checkpoint is read.

A checkpoint is written in the background, so the one a stopped worker leaves can be older than its last model
responses. The worker also writes `usage.json` at each model response, before it acts on the response: the usage
total and the number of model responses it covers. When that file covers more responses than the checkpoint holds,
the returned response states its usage total and the gap `usage_newer_than_checkpoint` records both counts. The
transcript stays the checkpoint's. Without a newer `usage.json`, as with a runtime bundle prepared before this
file existed, the checkpoint's own total is returned.

Partial checkpoints remain available for failure inspection; they never authorize grading. Transient artifact
transfer failures receive one retry within the existing capture deadline. Worker startup and supervisor failures
retain up to 2,000 characters of output-log diagnostics after artifact capture.
