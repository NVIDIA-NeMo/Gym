# prefix_pass_k_agent

Agent for **prefix pass@K**: how often a candidate model finishes a task when it takes over at the decisive turn T of a
captured agent trajectory.

For each rollout the agent:

1. attaches to the task sandbox the resources server created (`/seed_session` returns its handle; `sandbox_provider`
   names a provider config such as `nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml`);
2. replays the trajectory's turns 1..T-1: the assistant turns verbatim, each command re-executed so the repository
   reaches the state the trajectory was in;
3. hands over to the candidate model for up to `max_forwards` turns;
4. returns, and the resources server grades the result with the benchmark's own verifier.

K rollouts of a row (`num_repeats`) give its mean reward (pass@1) and pass@K. The loop reimplements mini-swe-agent's,
on either of its wires: `backticks` or `function_calling` (see `responses_api_models/base_model`). The observations it
renders mirror the captured harness exactly, because the candidate reads them.

## Environments without a sandbox

Some environments keep their state in the resources server and serve their tools as `POST /<tool name>` on the seeded
session (AutomationBench). With `tool_executor: resources_server` the agent attaches to no sandbox: every call, replayed
or generated, goes to that endpoint with the session's cookies, the server's reply text is the tool turn, and `/verify`
scores the state the calls left. Every named call is sent, so the server answers an unknown tool or bad arguments the
way the captured harness did. The exception is a name that is not a tool's: one of the server's own routes
(`seed_session`, `verify`, `close_session`, `aggregate_metrics`, `mcp`, `run`) or anything outside `[A-Za-z0-9_-]`. Such
a call is not sent, and the model reads `Tool '<name>' does not exist.` as the tool turn. A call the server fails to
answer (a non-2xx reply or a dropped connection) aborts the attempt and masks the sample, as a sandbox failure does; a
request that may have reached the server is never sent twice, because the first copy may have changed the state.
`/verify` releases the session; an attempt that ends before it (a model error, a cancelled rollout) closes the session
with `/close_session` when the seed reply named it. This executor needs the `function_calling` wire; the git and
network options below are sandbox-only and are refused with it.

Two limits of this executor:

- **A server that answers a model's mistake with an error status masks the sample.** AutomationBench answers an unknown
  tool or bad arguments with HTTP 200 and an error text, so the model reads it and the attempt goes on. A server with
  typed tool endpoints answers the same mistakes with 404 or 422, and this executor aborts and masks on those, where
  `simple_agent` hands the reply to the model. The statuses are not told apart because a lost session is a 404 too.
  Check `mask_sample` rates before using this executor with such a server.
- **An attempt that ends before `/verify` can leave its session on the resources server.** The seed reply names the
  session only when checkpointing is enabled on the resources server; without it the agent has no ID to close, and
  the session stays until the server restarts. A `/close_session` that fails or exceeds its 30 seconds is logged and
  not retried.

## Configuration

| field | default | notes |
|---|---|---|
| `wire` | `backticks` | must match the wire the trajectories were captured on |
| `tool_executor` | `sandbox` | `sandbox`: commands run in the task container; `resources_server`: calls go to the resources server's tool endpoints (above) |
| `sandbox_provider` | none | required with `tool_executor: sandbox` |
| `max_forwards` | 3 | candidate turns after the handover; `null` takes each row's `prefix_pass_k.max_forwards`, which must be an integer |
| `on_unparsed_forward` | `resample` | a forward with no usable call: `resample` spends it and samples again from the same transcript (the SWE reference bridge); `stop` ends the candidate's turns, as a verifiers-style harness ends a rollout on a turn without tool calls |
| `replay_assistant_text` | false | keep the captured assistant text of function-calling prefix turns next to their calls; the model server decides whether it reaches the prompt |
| `step_timeout` | 60 | seconds per command |
| `interpreter` | none | e.g. `[bash, -c]`: run each command in a fresh interpreter, as mini-swe-agent does, so `BASH_ENV` is sourced |
| `exec_env` | UTF-8 locale | variables exported before every command |
| `commit_worktree` | false | commit the working tree before grading, for verifiers that grade committed work only (DeepSWE) |
| `outcome_policy` | commit-specific shared stage policy | only `fail` and `count_as_zero`; controls required-commit failures independently of attribution |
| `record_git_state` | false | record whether HEAD moved and how many files are staged or untracked before grading |
| `uncommit_worktree` | false | before grading, fold commits, staged edits and new files back into unstaged edits, for verifiers that grade `git diff` (SWE-bench Verified) |
| `offline` | false | before the replay, make hostnames unresolvable in the sandbox, for traces captured with no network (SWE-bench Pro); grading runs in the resources server's own sandbox and stays online |
| `relay` | false | post-trained candidates: relay the harness's own request to a chat model server, as the reference did, instead of the base-model bridge; a function-calling reply with no tool call is answered with mini's tool-call error rather than resampled |
| `tool_definitions_json` | none | the tool schema `relay` sends on the function-calling wire (base_model renders its own) |
| `handover` | target | `target`: hand over at the decisive turn T after replaying 1..T-1. `midpoint`: hand over halfway to T after replaying 1..floor((T-1)/2), adding the skipped turns to the budget so it still ends `max_forwards` turns past T |
| `handover_fraction` | 0.5 | where the `midpoint` handover sits: after replaying 1..floor(fraction * (T-1)) |
| `forward_budget` | none | a fixed number of turns after the handover for every row, replacing the per-row budget (the post-trained arms set one per benchmark) |
| `replay_through_target` | false | gold check, below |

## Required-commit outcomes

When `commit_worktree` is enabled, a failed required commit never contributes a stale verifier score. Later
Git mutations are skipped, and verification is still attempted to release the resources server's sandbox.

The `outcome_policy` uses Gym's shared `StageOutcomePolicyConfig`. Preparing the commit belongs to `verification`;
a forwarded typed failure keeps its known originating stage. Defaults count `git_worktree_commit_rejected` as
zero/unmasked with a `model` attribution convention; provider and transport failures are ungraded/masked. The kind
records the observed nonzero Git exit, not proof of model responsibility. Action and attribution are independently
configurable. The result saves `failure_outcome_action`, `failure_outcome_attribution`, and the structured
`_ng_failure_id` / `_ng_failure_events` report, including preserved provider event IDs and explicit causes.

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

Every rollout row also carries `forwards`, `unparsed_forwards`, `truncated_forwards` (unparsed forwards cut off at
`max_tokens`), `context_overflow`, `exec_errors` (command execution failures; replay/generation failures abort and mask the sample,
while required-commit failures follow `outcome_policy`),
`submitted`, and `prefix_observations_compared` / `prefix_observations_identical` (replay fidelity against the captured
observations).

Two fields make a rollout re-gradable without the model:

- `worktree_patch`: everything the rollout changed since its starting commit (commits, staged and unstaged edits, new
  files), as one binary patch taken before any grading-side git steps. A verifier change that only alters how the
  patch is collected can be re-run on this patch alone.
- `candidate_turns`: every forward's raw model output, unparseable ones included. With the row's prefix, the whole
  rollout replays in a fresh sandbox, for verifiers that need the environment rather than a patch.

## Usage

See `benchmarks/prefix_pass_k/README.md`: `verified.yaml` (SWE-bench Verified, backticks), `deepswe.yaml`
(DeepSWE, function calling) and `pro.yaml` (SWE-bench Pro, backticks).

## Tests

```bash
gym env test +entrypoint=responses_api_agents/prefix_pass_k_agent
```

# Licensing information
Code: Apache 2.0
Data: N/A

Dependencies
- nemo_gym: Apache 2.0
