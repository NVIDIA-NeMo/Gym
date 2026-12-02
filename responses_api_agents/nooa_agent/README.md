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

## Sandboxed execution

`nooa.execution_mode: sandboxed` runs the complete NOOA agent in the task sandbox supplied by Resources.
NOOA stages its own runtime and closes its worker before disconnecting; Resources owns sandbox creation and teardown.
The runtime packages the launching Gym checkout with its unchanged root `pyproject.toml` and full core dependency set.
Tracked package source and assets are copied with their current contents; untracked files, Git metadata, and caches are excluded.
The controller therefore needs a Git checkout and Git installed. The package is installed into NOOA's private Python,
leaving the task's Python environment unchanged. Offline wheelhouses must be rebuilt whenever these packaged bytes change.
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

Sandboxed mode requires the Resources server to provide `sandbox_access`; otherwise seeding returns HTTP 422.
Its provider must support `AsyncSandbox.connect`. The Gym model server address must be reachable from inside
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


## Sandbox worker supervision

`sandbox_runner_timeout_seconds` bounds the worker execution budget; task metadata can shorten it. Exhausting that
budget is a time limit, not a retryable model or provider outage.

A worker that ran and then ended in a failure is returned as a `failed` response that carries its cause, and the
environment's `agent_outcome_policy` decides whether the task is graded, run again or failed:

- `agent_limit`: the supervisor confirmed that it stopped the worker at the deadline. The response holds the work
  the worker saved (the result it publishes when stopped, or else its last checkpoint) and has no output when
  nothing was saved. The saved trajectory keeps the `timeout_exceeded` reason. A result file the sandbox provider
  reports as not found, beside a checkpoint it serves, is a missing result, so the checkpoint is the saved work.
- `agent_run_error`: a worker that was killed (an exit code above 128), that exited unsuccessfully after saving
  work, or that published its own error, other than a dependency outage, after saving work.

The shared policy grades `agent_limit` and fails `agent_run_error` without grading or repeating it; a deployment
maps `agent_limit` to `fail`, or `agent_run_error` to `verify` or `retry`, in
`agent_outcome_policy.by_failure_kind`. Each reply that carries such a response forwards one failure event for it
(boundary `harness`, stage `agent`, operation `harness.run`), with the same ID on a repeated request.

Three outcomes at the deadline are not a limit. Saved work that could not be read in full, after the transfer's
retry or its time budget, stays an error and is not graded. A dependency outage the worker published before
closing reached the deadline stays an HTTP 503. A result the worker published without an error of its run is
returned as it is, because the worker publishes it before it closes its clients and the run had ended by then: a
finished answer stays `completed`, a run that ended on one of its own limits stays `incomplete`, and a model
rejection keeps its own cause and upstream status. Only a worker the supervisor stopped, which publishes its work
with a cancellation, or one that left a checkpoint alone, reports the limit. A worker that ended on its own
without saved work may never have started its task and stays an error. A
checkpoint is the response of such a failed run; it is never returned as a completed one. Transient artifact
transfer failures receive one retry within the existing capture deadline. Worker startup and supervisor failures
retain up to 2,000 characters of output-log diagnostics after artifact capture.
