# Sandboxed mini-SWE

> [!WARNING]
> **`miniswe_sandboxed_agent` is deprecated in favor of `mini_swe_agent` agent sessions.**
> For Harbor task folders without `[agent].user`, use `gym eval run <tasks> --agent mini_swe_agent/mini_swe_agent_sandboxed`
> with the same model and sandbox options. See [the replacement's agent sessions](../mini_swe_agent/README.md#agent-sessions).
> Both legacy and session configurations log one warning at startup. Existing entrypoints and configs keep working;
> no removal date is set for this adapter. Use the replacement for new integrations.
>
> Legacy `/run` benchmark presets (for example [`benchmarks/terminal_bench_4/miniswe_legacy_agent.yaml`](../../benchmarks/terminal_bench_4/miniswe_legacy_agent.yaml))
> must stay on this adapter until their environment-server migration; changing only the agent name is insufficient.
> Terminal-Bench-Science's default `miniswe` preset has migrated to Harbor with `mini_swe_agent`; its
> `miniswe_legacy_agent` preset retains this `/run` adapter. Tasks with `[agent].user` must keep this
> adapter because the replacement refuses a task user. Other Harbor task folders can migrate now;
> the replacement does not establish new benchmark qualification or guarantee identical scores.

Run pinned mini-SWE 2.4.6 directly in a resource-owned Linux sandbox, using its
native CLI, `DefaultAgent`, `LocalEnvironment`, and `litellm_response` model.
The legacy `/run` path uses [the TB4 profile](../../benchmarks/terminal_bench_4/miniswe_legacy_agent.yaml) with
[TB4 resources](../../resources_servers/terminal_bench_4/README.md).

`harness.py` supplies execution and trajectory conversion; it imports no benchmark
code. `/run` seeds the resources server, connects to its sandbox, stores session
state, calls `responses()`, and sends the result to resources `/verify` after
stopping agent processes. Resources owns provisioning, grading, and destruction.
`/v1/responses` requires a connected session and owns working-directory discovery,
config and model routing, harness setup, and execution. It neither provisions nor
grades. Retried responses share setup and execution for the same message.
Retried `/run` calls share one execution and forward the seeded resource cookies.

## Harbor episodes

Harbor tasks run this agent on an episode session instead of `/run`:

```bash
gym eval run <task folder | harbor:org/name@tag> --agent miniswe_sandboxed_agent --sandbox <provider> ...
```

The command binds the unbound template in
[`configs/miniswe_sandboxed_agent.yaml`](configs/miniswe_sandboxed_agent.yaml) to the
run's model and sandbox provider, and the Harbor environment server drives the session:

1. `/v1/agent_sessions` seeds the session with `sandbox_access` (the sandbox the
   environment server provisioned and its working directory). The agent connects to it
   and provisions nothing itself. A required tool grant is accepted only for an MCP server
   that `task.json` lists, which mini-SWE starts itself (the Harbor environment server grants a task's MCP servers as required);
   any other required grant, such as a Resources Server's own tool, is refused with HTTP 422.
2. `/v1/responses` receives the task instruction as the input. The in-sandbox tool
   grants (`mcp_servers`, `skills_dir`) come from the `task.json` the environment server
   left in the sandbox, and are read before the turn is bound, so an overlapping retry
   of the first request waits for the binding and replays it.
3. `/v1/agent_sessions/close` releases the transport; the environment server verifies
   and stops the sandbox.

`resources_server` is optional on this path and is only used by the legacy `/run`
route, which seeds and verifies against a TB4-style resources server. Two kinds of
timeout are told apart: a setup failure or a setup timeout (the harness never started,
the sandbox is untouched) is a `503`, so the environment server masks the episode and
it is retried, while an execution timeout is the agent's own result, returned with
`miniswe_termination = "timeout"` and verified like any other answer.

## Setup and model access

Task images need `bash`, `uname`, `tar`, and `setsid`; preinstalled Python, pip,
curl, and CA certificates are unnecessary. Setup detects the sandbox architecture
and libc using shell commands, then installs Python 3.13.12 and uv 0.10.12 as the
task user. Both archives are downloaded by Gym and cached under
`$TMPDIR/nemo-gym-miniswe-assets` (or `/tmp`), shared across tasks. Concurrent
initial setup requests share the downloads, and Python archives are checksum
verified. Downloads are pinned separately for x86-64/ARM64 and glibc/musl.
The sandbox never downloads these assets from GitHub; PyPI access is still needed
for the isolated mini-SWE environment. `runtime/requirements.txt` pins mini-SWE
2.4.6, LiteLLM 1.106.0 with its MCP extra, and MCP 2.2.0. This environment must
not inherit Gym's MCP v1 SDK: LiteLLM's Responses adapter imports MCP v2 types
even for ordinary function tools. Task MCP clients remain in their separate
MCP v1 environment. LiteLLM uses its bundled model-cost map.

The native agent calls Gym's rollout-prefixed `/v1/responses` endpoint directly.
Gym's model wrapper retains model-call and training-token capture; every request
includes the resource session's `x-session-id` header. Set
`sandbox_model_base_url` when the configured model address is not reachable from
the sandbox. The TB4 override is `++tb4_sandbox_model_base_url=...`; an optional
`/v1` suffix is accepted and any reverse-proxy path is preserved.

The caller supplies the task instruction, task user and working directory,
setup/execution budgets, optional skills/MCP configuration, and artifact path.
Setup has a separate 360-second budget. Execution uses the smaller of the task's
budget and `agent_max_timeout_sec`. Default artifacts are written to
`results/miniswe_sandboxed_agent/<session_id>/`; TB4 uses its configured jobs'
`agent/` directory. `artifact_directory` can override the location per run.

## Native behavior and observability

The CLI loads `mini.yaml` from the pinned package and overlays the task/model
configuration. Defaults remain unlimited steps, a 600-second command timeout,
and disabled cost limits. TB4 selects 500 steps and a 30-second command timeout;
`++tb4_max_steps`, `++tb4_step_timeout_sec`, and `++tb4_agent_max_timeout_sec`
override those values. `context_window`, unset by default, is the model's context window in
tokens: with it, a model server error after an answer that used up the window ends the run
as a context overflow (`++tb4_context_window` for TB4). Completion follows mini-SWE's
`COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` convention. Native observations use the
package's first/last 5,000-character bounds and preserve raw output in trajectories.
There is no context compaction. Native format-error recovery and exception names
are retained, including `RepeatedFormatError` and `ContextWindowExceededError`.
Gym disables extra SDK/model retries; the model server retains its retry policy.

One behavior departs from published mini-SWE 2.4.6. There, a process that a command
detached (`setsid`) and that keeps the command's output open holds the command past
its timeout, up to the whole agent budget. Here the command returns at its timeout,
at most 5 seconds late, and the detached process keeps running. Every result records
this in `harness_patches`, next to `harness_version` (on an episode session, in the
response metadata as `miniswe_patches` and `miniswe_version`). `timed_environment.py` refuses
to start on a mini-SWE version where the change would not take effect.

`trajectory.json` is the unmodified native transcript; `agent.log` contains CLI
stdout/stderr. With `observability_enabled: true`, Gym projects saved decisions,
reasoning, tool results, return codes, completion timestamps, usage, and native
model response references into `ng_agent_observations` and `ng_trajectory`.
LiteLLM's response-ID envelope is decoded to join Gym's original capture IDs.
Missing aggregate usage stays unknown. Submission is separate from verifier success.

Removing the custom wrapper has these limits:

- Gym’s native Bash execution wrapper records observed start/end timestamps and
  monotonic durations for supported tool executions. Older or incomplete native
  records can still lack those facts; Gym records the observation-gap code
  `tool_timing_unavailable` (not a failure kind) rather than estimating missing
  timings.
- A correlated native `Submitted` exit records the submit command as completed,
  with its observed start/end timestamps and duration. It carries no final
  tool-output body. Older or partial artifacts without that exit evidence remain
  incomplete. Submission completion alone does not establish verifier success
  or full conformance.
- Native trajectories are saved after each step. A forced kill during a model
  request or command can lose the active step, or leave a partially written
  trajectory. Gym model-server capture remains independent of that file. A run
  that exits abnormally with a saved trajectory but no exit status was killed
  mid-run and is reported as `killed`; without a saved trajectory it stays an
  infrastructure error.
- Wrapper-specific runtime metadata and `OutputTokenLimitExceeded` normalization
  are removed. Native termination names and CLI logs are retained.
- MCP tools remain available through a persistent task-local CLI session, but
  native Responses observations do not promote MCP image blobs to multimodal
  inputs. Such results remain command text subject to native output bounds.

Cancellation stops processes carrying the run's inherited environment marker,
including native shell commands in separate process groups, and registered MCP
process groups before verification. Resources must quiesce the sandbox if cleanup
fails. Shutdown uses one `shutdown_timeout_sec` budget for seed completion,
execution cleanup, and verification; resources expires abandoned seed sessions.

`benchmarks/terminal_bench_4/smoke.py` retains model captures, rollout JSONL,
health summaries, and source hashes. `--host` selects a service address reachable
from remote sandboxes. Three-step smokes validate execution and verification,
not task-solving accuracy. The TB4 profile retains one repeat; the three-repeat
protocol requires `++num_repeats=3`. Selecting this profile does not establish
benchmark coverage or exact methodology parity.
