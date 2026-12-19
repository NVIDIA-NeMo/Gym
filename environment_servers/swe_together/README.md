# SWE-Together

This environment runs the 109 pinned SWE-Together tasks with an OpenCode candidate,
a single model call for each user-simulator consultation, and a separate agentic
judge. Use the [benchmark recipe](../../benchmarks/swe_together/README.md) to prepare
the task assets and runtime manifest, configure the model routes, and collect rollouts.

The server owns each episode's task and grading sandboxes. Agent server processes
are shared; each episode seeds and closes its own agent sessions. After setup,
one interaction deadline covers candidate activations, repository inspection, and
simulator calls. Setup, grading, and cleanup have separate budgets. Native OpenCode
continuation receives only each new user message. The simulator cannot end an
episode: the environment stops on the interaction budget, 15 resumes, or four
consecutive no-ops.

An activation that would run into the interaction deadline gets a time limit that
ends `activation_reply_reserve_seconds` (60 by default) before it, or half of the
remaining budget when less than twice the reserve is left. The candidate stops
itself at that limit and returns its own reply, with its output, usage and the agent
outcome that names its time limit. The episode then stops on the interaction budget
without another simulator call.

A candidate that does not reply in time is stopped by the environment: at the
interaction deadline, the environment cancels its HTTP wait and closes the
candidate session before grading. Confirmed native close evidence represents an
interrupted final activation explicitly; unavailable output and usage remain
unknown. Cleanup time never grants another execution budget. Per-turn execution
budgets start when the adapter accepts an activation: preceding transport delay
consumes the interaction budget but can extend that turn's wall-clock duration.
The merged relative-budget API cannot enforce an earlier transport-inclusive turn
deadline while preserving native continuation.

Grading begins after confirmed candidate shutdown. The environment restores the
complete initial task working directory and every repository discovered during
setup into a fresh sandbox running the same pinned image. This includes ignored
and untracked files, binary data, nested repositories, file modes, symlinks, and
Git state. Initial roots are deduplicated and their contents replaced, reproducing
deletions too. Transfer uses the image's existing user and retains existing root
directories, so an owned `/workspace` does not require write access to `/`.
Unreadable or unwritable task paths fail explicitly with the path and user identity.
An unwritable baseline subtree is retained only after its complete membership,
bytes, modes, ownership, modification times and symlink targets match the archive.
Differences and hardlinks involving such a subtree fail before replacement.
The candidate writes a SHA-256 checked archive to its private shared mount. The
trusted helper seals a separate copy, and the fresh judge mounts that copy read-only.
Only the small manifest and restore receipt pass through the environment host;
archive bytes stay on shared storage until episode cleanup unless refusal acceptance
requires a durable host copy. The filesystem boundary
is the initial task roots; system directories and live processes come from the
pinned image, and harness runtime and credential directories are excluded.
Repository diffs are retained for simulator context and judge evidence; they are
not used to reconstruct the submission.

Only after replication does the environment add the frozen rubric and test assets
to the grading sandbox. The judge runs once, closes, and then its verdict is read.
A valid verdict is read even after a failed native outcome; the original outcome
and transport error remain separate evidence. Missing or invalid verdicts remain
unmeasured, masked results with independent cleanup receipts. Infrastructure failures are never
converted into candidate zeroes. With `accept_judge_refusals`, a structured judge
refusal without a verdict is accepted only after retaining a checksum-verified
submission archive and pinned task metadata. It remains a masked zero and is
reported as an explicit evaluation exclusion, settled without automatic retries.
Other judge errors and all candidate/capture/cleanup checks retain their behavior. The environment parses task memory declarations
explicitly and retains the declared resource limit.

Correctness uses the frozen rubric weights and a 0.85 pass threshold. User
Correction and Intent Coverage are reported separately using accepted simulator
messages, including simulator actions and original-intent progress. `judge_all`
scores every smoke submission; the `reference` profile scores shorter-than-100-character patches as zero, as
the source scorer does. These profiles are recorded in every result.
Malformed interaction-model output remains an unmeasured metric; raw responses
and normalized coverage tables are retained as diagnostics. An explicit valid
no-match result still scores zero.

Artifacts under `artifact_root/<episode>/` include task/runtime provenance, exact simulator inputs and decisions, incremental diffs, frozen-state manifests,
judge outcome/verdict, interaction metrics, and owner/borrower cleanup receipts.
Task assets remain host-only until each role needs them. Runtime mounts are private
and read-only, and sandbox network policy must default to deny.

The task manifest, simulator, prompts, and scoring mechanics are adapted from
[Togetherbench/SWE-Together](https://github.com/Togetherbench/SWE-Together) at
`891d19eb4b3a64a47c3d49bbd066a311e0133254`; see `UPSTREAM_LICENSE`. The simulator's
old second model-call fallback is deliberately omitted: one consultation produces
one non-agentic model response, with local parsing of that response.

## Model-call evidence and ownership limitation

With model-call capture enabled, simulator requests and responses remain in the
episode's capture scope and can be correlated with the generated user messages.
They have no standardized invocation owner in the shared trajectory contract.
Consequently, `ownership.call_owner` and `steps.attempt_accounting` conformance
checks can fail on simulator calls even when capture and message correlation are
complete. This accepted limitation is separate from missing candidate steps or
failed model requests, which still require investigation.

SWE-Together's interactive simulator does not justify a shared environment-owner
contract solely for this benchmark: that additional surface offers limited value
over the existing captured and correlated evidence. Simulator calls remain visible
without being relabeled as candidate or verifier calls or excluded from checking.

Interaction-scoring calls use the existing verifier ownership context. Each
physical judge session has its own capture key; its captured exchanges are merged
into the parent trajectory using the references in the judge's close reply. Raw captures
and ownership provenance are retained, and missing or ambiguous evidence remains
an explicit gap. Recognized Claude session-title housekeeping is excluded from
canonical judge calls with its reason recorded in provenance.

## Ownership, reuse, and restart behavior

When using a cell router, the runtime helper and all candidates and judges that
consume its shared cache and submission directories automatically carry the same
`nemo.nvidia.com/placement-group` metadata. The group lasts for that runtime
provisioner's lifetime, including helper startup retries; a new environment server
gets a new group. Consequently, one environment server's episodes share a cell.
This placement label leaves the existing network policy and per-episode file
isolation unchanged.

Shared HTTP servers with per-episode sessions follow
[`single_agent_turn`](../single_agent_turn/app.py) and
[`nemo_user_sim`](../nemo_user_sim/app.py). Seed prepares the adapter runtime and
session, each Responses request starts a bounded harness invocation, and close
confirms termination before grading. Server processes live until `gym env stop`.
SWE-Together owns its simulator, grading sandbox, and aggregation directly because
its interactive protocol coordinates these stages as one episode.

The environment provisions Python for inspection/state transfer and mounts the
recipe-selected verified OpenCode/ripgrep files read-only.
Agents install their own runtimes at seed. Candidate swaps must implement native
continuation and the requested observation capabilities; unsupported adapters fail
before execution. Judge swaps require ordinary seeded Responses calls, relative timeouts,
and truthful close responses. Benchmark-specific instances live in the recipe, so
other benchmarks can compose the same base agent configurations independently.

Grading lifetimes vary by benchmark: [SWE-bench](../../resources_servers/swebench/app.py)
creates a fresh verifier sandbox and transfers a Git diff, while
[Terminal Bench 2.1](../../resources_servers/terminal_bench_2_1/app.py) verifies in
the existing task sandbox. SWE-Together follows the fresh-sandbox approach and
transfers the full declared task roots because its judge examines more than a patch.

Separate candidate and judge sandboxes keep withheld tests and rubric unavailable
during interaction and give grading a clean process state. The sealed shared archive
preserves ignored files, binary data, deletions, and nested Git state, which a patch
alone cannot represent. Terminal Bench 4 also shares files between roles through
an episode-owned filesystem. Its shared-directory initialization and archive helpers
are candidates for consolidation with this transfer path; this change leaves that
benchmark unchanged.

Gym's [sandbox transfer helpers](../../nemo_gym/sandbox/transfer.py) copy archives
through the host and may change the execution user. This transfer stays beside
SWET because the benchmark requires sealed shared-storage copies, replacement of
declared roots including deletions, and preservation of protected image subtrees
under the image's existing user.

### Judging a saved answer again

A judge failure after the seal keeps the sealed archive with the run, as
`submission/state.tar.gz` beside its manifest in the episode's artifact directory.
It is as large as the frozen task state, about 290 MB per judge failure on the shipped
tasks, so a run with many judge failures grows by that much each. Nothing deletes it: it
goes when the run's folder goes. Judge-only recovery (`gym eval resubmit <job> swe_together --recover`, or
`gym eval reverify --judge-failed-only`) then calls this server's `/verify`, which
checks the archive against its manifest, seals it into a fresh session, restores it
on a fresh judge sandbox of the pinned image, leases the episode's saved dependency
policy again, and runs the same judge on the saved `final.patch`. Its files go to a
`rejudge-<id>` folder beside the first judge's. Interaction metrics are not
measured again; the reply carries the episode's saved `interaction.json`. With
`accept_judge_refusals`, a judge that refuses again excludes the row as in the
episode, and the episode's `regrade-task.json` names the kept archive. An episode without a kept
archive, such as one whose freeze failed or one collected before this change, fails
again as a judge failure (`submission_not_kept`). A re-judge that fails again, the
end-of-run pass included, spends one attempt of the rollout's cap
(`NEMO_GYM_MAX_ROLLOUT_ATTEMPTS`). A judge failure that has used every attempt is not
re-judged, and `--extend-attempts` does not raise its cap.

Crash recovery currently restarts the entire episode. OpenCode's persisted native
conversation, simulator state, task filesystem, and remaining interaction time must
be restored together before checkpoint boundaries can safely resume an episode.
The base environment explicitly supports restart-only participants, and the environment does not expose continuation boundaries. An activation's replay receipt protects
HTTP retries within the running session; it does not claim crash recovery.
