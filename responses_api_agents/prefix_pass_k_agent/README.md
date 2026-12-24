# prefix_pass_k_agent

Agent for **prefix pass@K**: how often a candidate model finishes a task when it takes over at the decisive turn T of a
captured agent trajectory.

Every arm runs the agent as a session agent behind an Environment Server (`single_agent_turn_legacy`; see the arm
configs in `benchmarks/prefix_pass_k/`). For each rollout:

1. The Environment Server seeds the resources session from the row's task fields, then seeds this agent's session
   with what the episode acts on and the row's `agent_context`:
   - `tool_executor: sandbox` (the SWE arms): the task sandbox the resources server started, lent as
     `sandbox_access`. The agent borrows it, takes it offline with `offline`, and records its starting commit.
   - `tool_executor: resources_server` (AutomationBench): the session's `direct_http` tool grant, for environments
     that keep their state in the resources server and serve their tools as `POST /<tool name>`.

   The context names the row's prefix file, `agent_context.agent.artifacts.prefix_pass_k`, under the agent's
   `agent_context_root` (prefixes run to hundreds of KB, past agent_context's inline limit). The agent reads it at
   seed and refuses (422) a seed without the sandbox or grant its executor needs, without the file, with a malformed
   prefix, or whose row budget is not an integer.
2. In its one activation the agent replays turns 1..T-1 (the assistant turns verbatim, each command or call
   re-executed, so the environment reaches the state the trajectory was in) and hands over to the candidate model
   for up to `max_forwards` turns. On the sandbox executor it then takes the git steps grading needs
   (`record_git_state`, `worktree_patch`, `commit_worktree`, `uncommit_worktree`) while it still holds the sandbox.
3. The Environment Server closes the agent session (the agent releases a borrowed sandbox; the resources server owns
   and stops it), verifies with the benchmark's own grader, and closes the resources session on every path, so an
   attempt that fails partway leaves nothing behind.

K rollouts of a row (`num_repeats`) give its mean reward (pass@1) and pass@K. The loop reimplements mini-swe-agent's,
on either of its wires: `backticks` or `function_calling` (see `responses_api_models/base_model`). The observations it
renders mirror the captured harness exactly, because the candidate reads them.

A command the sandbox could not run at all, or a call the server never answered (a dropped connection), is never
resent, because the first copy may have changed the world; it fails the activation, and the Environment Server
dispatches the episode again instead of scoring a world the candidate did not make. A required commit that fails
fails the turn with its classified cause and failure report (see Required-commit outcomes below).

## The resources server's tools

With `tool_executor: resources_server` every call, replayed or generated, goes to the grant's `POST /<tool name>`
with the grant's cookies and headers and the model's call id (`X-NeMo-Gym-Tool-Call-Id`); the server's reply is the
tool turn whatever its status, as `simple_agent` hands it over, so an unknown tool or bad arguments are the model's to
read. A name that is not a tool's (one of the server's own routes, `seed_session`, `verify`, `close_session`,
`aggregate_metrics`, `mcp`, `run`, or anything outside `[A-Za-z0-9_-]`) is not sent, and the model reads
`Tool '<name>' does not exist.` A lost session answers 404, which the candidate reads, and its `/verify` masks the
sample. This executor needs the `function_calling` wire; the git and network options below are sandbox-only and are
refused with it.

## Configuration

| field | default | notes |
|---|---|---|
| `wire` | `backticks` | must match the wire the trajectories were captured on |
| `tool_executor` | `sandbox` | `sandbox`: commands run in the task sandbox the session is lent; `resources_server`: calls go to the session's tool grant (above) |
| `agent_context_root` | none | the directory a session's prefix file is named under; relative to the Gym root; required |
| `max_forwards` | 3 | candidate turns after the handover; `null` takes each row's `prefix_pass_k.max_forwards`, which must be an integer |
| `on_unparsed_forward` | `resample` | a forward with no usable call: `resample` spends it and samples again from the same transcript (the SWE reference bridge); `stop` ends the candidate's turns, as a verifiers-style harness ends a rollout on a turn without tool calls |
| `replay_assistant_text` | false | keep the captured assistant text of function-calling prefix turns next to their calls; the model server decides whether it reaches the prompt |
| `step_timeout` | 60 | seconds per command |
| `interpreter` | none | e.g. `[bash, -c]`: run each command in a fresh interpreter, as mini-swe-agent does, so `BASH_ENV` is sourced |
| `exec_env` | UTF-8 locale | variables exported before every command |
| `commit_worktree` | false | commit the working tree before grading, for verifiers that grade committed work only (DeepSWE) |
| `outcome_policy` | commit-specific shared stage policy | only `fail` and `count_as_zero`; classifies required-commit failures independently of attribution (recorded in the turn's stats; see Required-commit outcomes) |
| `record_git_state` | false | record whether HEAD moved and how many files are staged or untracked before grading |
| `uncommit_worktree` | false | before grading, fold commits, staged edits and new files back into unstaged edits, for verifiers that grade `git diff` (SWE-bench Verified) |
| `offline` | false | before the replay, make hostnames unresolvable in the sandbox, for traces captured with no network (SWE-bench Pro); grading runs in the resources server's own sandbox and stays online |
| `relay` | false | post-trained candidates: relay the harness's own request to a chat model server, as the reference did, instead of the base-model bridge; a function-calling reply with no tool call is answered with mini's tool-call error rather than resampled |
| `tool_definitions_json` | none | the tool schema `relay` sends on the function-calling wire (base_model renders its own) |
| `handover` | target | `target`: hand over at the decisive turn T after replaying 1..T-1. `midpoint`: hand over halfway to T after replaying 1..floor((T-1)/2), adding the skipped turns to the budget so it still ends `max_forwards` turns past T |
| `handover_fraction` | 0.5 | where the `midpoint` handover sits: after replaying 1..floor(fraction * (T-1)) |
| `forward_budget` | none | a fixed number of turns after the handover for every row, replacing the per-row budget (the post-trained arms set one per benchmark) |
| `replay_through_target` | false | gold check, below |

Terminal-Bench switches (all off by default; `benchmarks/prefix_pass_k/terminal_bench_2_1.yaml` turns them on, and
[terminal-bench.md](../../benchmarks/prefix_pass_k/terminal-bench.md) says what each reproduces). All are sandbox-only:

| field | default | notes |
|---|---|---|
| `prefix_transcript` | `live` | `captured`: show each prefix step's `captured_messages` verbatim while its `commands` still run |
| `new_session` | false | run every command under `setsid -w`, so background jobs outlive the command that started it |
| `sandboxed_harness_output` | false | report results as mini_swe_agent_sandboxed_agent did: the sandbox's status text appended, a kill at the timeout reported by that text |
| `keep_candidate_text` | false | keep the candidate's generated text on its own turns |
| `submit_without_running` | false | a command naming the submit sentinel submits without running |
| `grade_wait_bg_s` | none | before grading, wait up to this many seconds until processes started after the session was seeded stop using CPU |
| `grade_wait_io` | false | with `grade_wait_bg_s`, a process that still reads or writes also counts as busy |
| `report_agent_sandbox_oom` (base setting) | false | a sandbox the provider reports OOM-killed while a command runs ends the turn as a failed response of kind `provider_oom_killed`, on which the Environment Server's `agent_outcome_policy` acts (by default it verifies), instead of failing the turn for a retry |
| `track_git` | true | false: read no starting commit, so no harness git command runs in the sandbox (`worktree_patch` stays empty) |

## Required-commit outcomes

When `commit_worktree` is enabled, a failed required commit never contributes a verifier score. Later Git mutations
are skipped, and the turn fails with its classified cause (`AgentOutcome`) and its failure report. The selected
event is the agent's `agent.git_worktree_commit` operation under the cause's kind, with a provider event and its
explicit causes beneath it. The Environment Server closes the sessions without verifying and applies its agent
outcome policy: it retries a transient provider failure and fails the rest, so a rejected commit is ungraded.

The `outcome_policy` uses Gym's shared `StageOutcomePolicyConfig`. Preparing the commit belongs to `verification`;
a forwarded typed failure keeps its known originating stage. Defaults classify `git_worktree_commit_rejected` as
`count_as_zero` with a `model` attribution convention, and provider and transport failures as `fail`. The kind
records the observed nonzero Git exit, not proof of model responsibility. Action and attribution are independently
configurable. The turn's stats (`response.metadata.prefix_pass_k`) save `failure_outcome_action`,
`failure_outcome_attribution`, and the structured `_ng_failure_id` / `_ng_failure_events` report. An Environment
Server cannot yet take a counted zero from an agent, so `count_as_zero` is recorded there but not applied: a rejected
commit is left out of pass@k rather than scored 0 (#7441).

To leave a rejected commit ungraded and classify its responsibility as unknown:

```yaml
outcome_policy:
  by_stage:
    verification:
      by_failure_kind:
        git_worktree_commit_rejected: fail
  classification:
    by_stage:
      verification:
        by_failure_kind:
          git_worktree_commit_rejected: unknown
```

Only `fail` and `count_as_zero` are supported at this boundary. Configuring `retry` or `verify` fails validation;
commit preparation does not inherit the shared verifier retry or agent OOM counting defaults. Success keeps the
verifier's measured reward. These settings apply to the required-commit boundary, not failures while replaying
or generating candidate commands.

## Validating a pool

Both checks take no model turns, so run them at `num_repeats` 1:

- **gold check** (`replay_through_target: true`): replays turns 1..T, then the row's `prefix_pass_k.suffix` (turns
  T+1..N) where it carries one, for pools whose decisive turn is not the last one the task needs; every row must resolve.
- **contamination screen** (`max_forwards: 0`): replays turns 1..T-1; no row may resolve.

A pass@K of 0 is more often a broken replay than a weak model.

## Per-rollout diagnostics

The agent's account of each rollout rides in its verified response as one JSON string, `response.metadata.prefix_pass_k`.
It carries `forwards`, `unparsed_forwards`, `truncated_forwards` (unparsed forwards cut off at
`max_tokens`), `context_overflow`, `exec_errors` (command execution failures; replay and generation failures fail the turn,
while required-commit failures follow `outcome_policy`),
`submitted`, `prefix_observations_compared` / `prefix_observations_identical` (replay fidelity against the captured
observations), `prefix_pass_k_id` (the row's task, trial and point, from its prefix file) and, with
`grade_wait_bg_s`, `bg_wait` (how long the grading wait took and why it ended).

Two fields make a rollout re-gradable without the model:

- `worktree_patch`: everything the rollout changed since its starting commit (commits, staged and unstaged edits, new
  files), as one binary patch taken before any grading-side git steps. A verifier change that only alters how the
  patch is collected can be re-run on this patch alone.
- `candidate_turns`: every forward's raw model output, unparseable ones included. With the row's prefix, the whole
  rollout replays in a fresh sandbox, for verifiers that need the environment rather than a patch.

## Usage

See `benchmarks/prefix_pass_k/README.md`: `verified.yaml` (SWE-bench Verified, backticks), `deepswe.yaml`
(DeepSWE, function calling) and `pro.yaml` (SWE-bench Pro, backticks), their `*_post_trained.yaml` arms, and
`automationbench.yaml` (AutomationBench, function calling, the resources server's tools), and
`terminal_bench_2_1.yaml` (Terminal-Bench 2.1, function-calling traces read on the fence wire).

## Tests

```bash
gym env test +entrypoint=responses_api_agents/prefix_pass_k_agent
```

# Licensing information
Code: Apache 2.0
Data: N/A

Dependencies
- nemo_gym: Apache 2.0
