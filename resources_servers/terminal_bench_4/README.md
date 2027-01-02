# TB4 resources server

Each episode automatically uses one `nemo.nvidia.com/placement-group` value for its
agent, verifier, EFS logs helper, and Compose services, seeds, and volume helpers.
Point the CPU provider at the cell router to distribute episodes while keeping
their storage and networking on one cell. Compose collections retain separate
volume directories and cleanup ownership.

With `environment.sandbox_split_endpoints: true`, any task whose agent or verifier
requires a GPU sends every role and helper directly to `OPENSANDBOX_DOMAIN_GPU`
using `OPENSANDBOX_API_KEY_GPU`; CPU tasks use the corresponding `_CPU` variables.
Set the GPU domain to the direct GPU deployment, rather than the CPU router.
Placement metadata is still sent to direct deployments, where it requires no
special routing behavior.

## Contract

`/seed_session` provisions the pinned task and returns its sandbox descriptor,
connection configuration, instruction, `task_id`, execution user, MCP/skills metadata,
and official agent timeout. An agent server connects to that sandbox and owns
harness setup, model calls, and the rollout loop. `/verify` collects artifacts,
runs the separate official verifier, and cleans up the task's resources.

Collected directories are sanitized as Harbor sanitizes artifacts before a separate
verifier reads them: symlinks that leave the artifact, FIFOs, sockets and device files
are skipped one by one, and setuid/setgid bits are cleared. The rest of the directory
is kept and graded. The artifact manifest lists each skipped entry under `refused`.

Seed requests include `task_name`, `task_ref`, `dataset_ref`, and `rollout_id`.
The task must match the configured manifest. The agent supplies a stable
`client_session_id`, so identical seed retries share provisioning before the first
cookie response. Verification retries share one finalizer and replay its result;
conflicting requests fail. Run one resources worker per artifact directory.

A seeded session has a resource-owned 10-hour deadline covering agent setup and
execution. Configure it with `seeded_session_timeout_sec` or the benchmark override
`tb4_seeded_session_timeout_sec`. The clock starts when the sandbox is ready;
retries do not extend it. If `/verify` has not claimed the session by the deadline,
resources quiesces the agent, destroys the owned resources, and releases its
concurrency slot. Late seed/verify requests receive HTTP 410, including after
restart. Expiry does not grade an abandoned rollout. Once `/verify` starts, its
normal verifier timeout and cleanup lifecycle take over.

The resources server retains the Compose creator, TTL renewal, and shared-volume
ownership throughout the episode. The agent closes its attached transport after
joining its harness worker, then submits its response, termination, execution
status, timings, and harness metadata to `/verify`. Failed setup skips grading;
a started agent is graded even after failure, cancellation, or timeout. Official
zero and nonzero grades survive agent failure or timeout.

If an executing agent's sandbox dies because it exceeds its memory or local
ephemeral storage limit, verification records a completed `reward: 0.0` and
cleans up without starting a verifier. These failures count in the pass-rate
denominator. `sandbox_resource_limit` retains the resource and provider evidence
in the rollout and trial result; `verifier_result.source` is
`sandbox_resource_limit`, and test counts remain null. The original agent
termination and diagnostics are preserved, but the result carries no
infrastructure-failure marker: the harness's failure events (such as a process
cleanup the dead sandbox could not confirm) stay on the row as observations,
with none selected as its failure. Recognition requires an explicit provider
death report. For memory limits, the provider must confirm the current sandbox
container's OOM death, including its sandbox and pod identity. Historical,
init-container, sidecar, and mismatched-identity reports stay ungraded. A generic
unavailable-sandbox report counts only when it carries the pod's own
ephemeral-storage-limit eviction.
Setup failures, node-pressure evictions, sandbox losses outside the agent's run, and a
verifier that fails to start retain their existing infrastructure-error handling.

A sandbox that gives no command status until the provider's recovery deadline
(`provider_status_unavailable`) while mini-SWE runs, with no such report, is often the
agent's own doing, so the official grade of what the agent left stands. The row keeps
the failure events as observations and sets `sandbox_lost_mid_run: true`. A trial stays
an infrastructure failure after any other failed request (refused credentials, an
invalid response, a single timeout), when the agent had already ended, when no saved
trajectory shows that it ever started, or when the verifier could not grade it.

`retry_lost_sandbox: true` on this server runs such a trial again instead, up to the
run's attempt limit; use it only when the cause is known to be infrastructure. Every
failed attempt is a row in the run's `*_failures.jsonl`, and `_ng_attempt_index` on a
trial's row counts the attempts before it, from 0.

An agent whose process was killed before it finished (`termination.reason:
killed`) also records a completed `reward: 0.0` without starting a verifier, with
`verifier_result.source` set to `agent_killed`. Once the process is gone, a kill by
the agent's own command and one by the per-process OOM killer look the same, and
either ends the attempt.

A verifier that runs past its own deadline, or that leaves no reward file, an
empty one or one that cannot be parsed, scores `reward: 0.0` and counts in the
pass-rate denominator. This is how Terminal-Bench scores it: Harbor never retries
these outcomes and counts a trial without a reward as 0. A native verifier timeout
returns `evaluation_completed: true`, `mask_sample: false`, and no failure kind or
reason; its timeout evidence stays in `verifier_diagnostics`. Missing, empty, or
malformed reward files keep `evaluation_completed: false`, name the exception in
`failure_reason`, and set `failure_kind: verifier_error`.
Only the verifier's own deadline makes a timeout:
a provider call that times out inside it, or a sandbox that reports no command
outcome, stays ungraded. So does a trial whose agent ended on an infrastructure
failure, whatever its verifier did next, because Harbor decides a retry from the
trial's first exception.

Preparation, test execution, reward retrieval and optional log transfer share the
original total task verifier deadline. Each command receives only the remaining
allowance; no phase starts a fresh budget. Infrastructure failures do not become
protocol zeros. A confirmed completed command's
successfully retrieved authoritative reward survives failures while collecting
optional logs or cleaning up local staging; those failures remain in
`verifier_diagnostics`. No verifier command is repeated.

A provider timeout or a lost status wait inside the deadline is not the
verifier's own timeout, so it remains ungraded. Environment-session results use the existing mask and failure fields;
legacy post-answer verifier failures use the same ungraded outcome. Earlier agent
infrastructure failures retain their legacy failure metadata. Saved answers are preserved,
and unsupported TB4 reverification does not authorize another agent attempt.

The existing configuration preflight still requires
`environment.default_exec_timeout_s` to cover the effective task verifier budget.
A deterministic incompatible configuration is rejected before task execution;
other sandbox setup failures retain their existing retry behavior.

The wire models in `models.py` are resources-owned. Agent implementations use
their own HTTP models and need not import this server. `termination.reason` accepts
`completed`, `timeout`, `nonzero_exit`, `killed`, `cancelled`, and `infrastructure_error`;
`agent_started` indicates whether execution began. `harness_metadata` is opaque
result metadata, independent of the selected harness.

Completed version-3 records can replay after a restart. Active records cannot
resume after resources-process restart. Shutdown drains active verification for
the configured grace period, then interrupts grading and awaits cleanup, including
provisioned sessions that never reached verification. Abrupt resources-process
death stops renewal; provider TTL is the sandbox cleanup fallback.

An attempt cut short is marked `interrupted` in its `result.json` and state
record, with the reason (`agent_killed` or `resources_shutdown`), so no later
reader takes it for a graded outcome. Each state record also keeps the Gym run id,
task, rollout and attempt indices the request carried (`gym_identity`). When a
resumed run sends a rollout again, as a new request, the server answers with the
recorded attempt of the same run, task and rollout instead of running it again,
marked `replayed_from`. It does so only when the agent finished normally and the
verifier ran after it: a completed termination, no exception, no `interrupted`
mark, and a completed, unmasked evaluation. Any other record runs the rollout as
before.

Model-call capture and harness trajectories belong to the agent server. Resource
artifacts, including collected remote `/logs/agent` files, remain under the trial
directory. The seed's connection configuration is used only for the internal
agent/resource exchange and is not persisted in session records.

## Test counts

Rollout output includes `num_tests_passed`, `num_tests_total`, `num_tests_failed`,
and `num_tests_skipped` alongside the official `reward`. These top-level numeric
fields also participate in Gym's generic aggregate metrics. Counts are retained
under `verifier_result` in the trial's `result.json`; full reports remain in
`verifier/`.

Counts come from the canonical `verifier/ctrf.json` summary, or from
`passed_cases`/`total_cases` in `verifier/trace_results.json`. They describe the
tests or cases in that report, which may omit checks performed outside the test
runner. Numbered CTRF reports are not added together. CTRF totals can include
pending or other outcomes in addition to passed, failed, and skipped tests.
Missing, malformed, or unsupported reports yield null counts. Verifier timeouts
also yield null counts. Report parsing diagnostics identify the source file.
The official reward and evaluation-completion rules remain unchanged.

## Episode sessions (SandboxAccess)

Harnesses that borrow a task sandbox through `SandboxAccess` (for example
`codex_agent` behind `single_agent_turn` or `single_agent_turn_legacy`) use the
shared resources-session protocol instead of the contract above, as
[Terminal-Bench 2.1](../../benchmarks/terminal_bench_2_1/README.md) does:

- `/seed_session` with a `ResourcesSeedSessionRequest` whose `task_data` is the task
  row (`task_name`, `task_ref`, `dataset_ref`) provisions the task as above, then
  returns `sandbox_access`: a direct connection through the top-level sandbox provider
  block named by `sandbox_provider_ref` (it must describe the same provider as
  `environment.sandbox_provider`), and the task's working directory as its user sees
  it. Seeds are idempotent per `resources_session_id`; a changed request is rejected.
- `/verify` with the task row, `responses_create_params`, and the agent's `response`
  grades once, as above; the session cookie names the episode. Termination comes from
  `response.status`: `completed`, `incomplete` (`timeout`, or `nonzero_exit` for
  `max_output_tokens`), and `nonzero_exit` for any other status, such as the `failed`
  response of an agent that died while its sandbox still runs (codex_agent's
  `verify_after_agent_error`). Identical retries replay the verdict. A verify for a
  closed or unknown session returns a masked sample (`mask_sample: true`, reward 0) with
  `failure_kind: session_lost`, or `session_expired` past the seeded-session deadline.
- `/close_session` fences the session first, so a seed still provisioning releases its
  sandboxes instead of lending them (HTTP 409), even if the close's caller stops waiting.
  It then waits for in-flight provisioning or grading, stops anything still running
  without grading it (finishing even if the caller disconnects), and fences late seeds.
  A sandbox that cannot be stopped fails the close and keeps the fence; a repeated close
  retries the deletion, and the provider TTL bounds it. A completed close keeps its fence
  for `session_close_retry_window_seconds` (default 300), so retried closes succeed and
  late seeds are rejected; set it to cover the caller's retry horizon.

The borrower runs as the sandbox's default user, so tasks that declare
`agent.user` are rejected with HTTP 422, and the access carries no agent timeout:
configure the harness timeout from the task's `agent.timeout_sec`. Split sandbox
endpoints are not supported in this mode.

## Prefix pass@K

`benchmarks/prefix_pass_k/terminal_bench_4_1.yaml` runs this server for prefix pass@K, where a row is one step of a
captured trajectory rather than the whole task. A task row may carry optional settings beside its identity
(`TaskRowSettings`), validated at seed (HTTP 422 if invalid); a row without them runs as before:

- `docker_image`, `verifier_docker_image`, `sandbox_resources` and `verifier_sandbox_resources`
  (`{"cpu", "memory_mib", "disk_gib"}`) replace the package's for that row.
- `network_policy` is the provider's egress policy for both sandboxes; a role the package declares offline stays
  offline.

Two settings, both off by default, change the grade:

- `per_test_reward`: a row passes when every test it names in `target_tests` and `no_break_tests` passes in the
  verifier's CTRF report (`/logs/verifier/ctrf.json`); a row with `task_level_reward` passes when the official reward
  is 1. The response carries each test's status (`tests`) and the official reward (`task_reward`). Only a verdict
  the verifier reached is regraded: an attempt it could not grade, a verifier timeout, or a zero decided without it
  (a sandbox resource limit, a killed agent) is scored as above. A verifier that wrote an official reward but no
  readable report is masked.
- `missing_report_is_failure`: with `per_test_reward`, such a verifier scores 0
  (`terminal_bench_4:no_test_report`) instead.

An explicit `sandbox_provider_options.resource_requests` mapping (rather than `limits`) is capped at each sandbox's
own limits.

## Other pinned Harbor datasets

`manifest_path` selects the pinned dataset. It defaults to Terminal-Bench 4.1; a relative
path is read from the repository root. Task names take the dataset's organization prefix, so
[Terminal-Bench-Science](../../benchmarks/terminal_bench_science/README.md) serves
`terminal-bench-science/<task>`. Its packages pass the same content-hash check.

Packages that ship only Dockerfiles leave `docker_image` unset. Supply images through
`environment.task_images`:

- `agent` and `verifier`: templates that accept `{org}`, `{task}` and `{digest}`.
- `service`: a template for Compose services that the package builds from a Dockerfile. It
  also accepts `{service}`, the Compose service name.
- `by_task.<task>.agent|verifier` and `by_task.<task>.services.<service>`: explicit per-task
  images, which take precedence over the templates. The server refuses to start when a key
  names a task its manifest lacks.

An image declared by the package always wins. A separate verifier without
`[verifier.environment]` uses the agent image, as in Harbor. A role with no image fails at
seed, before allocation.

Such packages' Compose files can build sidecars (`build:`). The server then runs each
sidecar's configured image, and `main` runs the agent image. It also applies Harbor's `CPUS`
and `MEMORY` Compose variables from the task's resources. These images have no published
name, so their `compose_image_configs` records are keyed `<task>/<service>`. Records keyed by
image name take precedence. `environment.compose_ignored_settings` lists Compose service
settings, or `networks`, that the deployment cannot enforce; they are removed instead of
rejected. It is empty by default, and a benchmark that sets it documents what it drops.

Two opt-in verifier settings adapt packages to a deployment. Both default to the package
values:

- `environment.verifier_resources_from_agent: true` gives a separate verifier environment
  that declares no CPUs or memory the agent environment's values. Without it, the provider
  default applies.
- `environment.verifier_timeout_overrides: {<task>: <seconds>}` replaces a task's
  `[verifier].timeout_sec`. An applied override is recorded in diagnostics. As with
  `by_task`, a key that names no manifest task stops the server at startup.

For local checks on a workstation, a single-container task can also use Gym's `docker`
sandbox provider. An offline verifier then runs with `docker run --network none`. EFS logs
and Compose still require OpenSandbox.

`environment.sandbox_provider` is an inline single-key provider block (the OpenSandbox default) or the name of a
top-level sandbox block that a provider config defines, as DeepSWE's `sandbox_provider: sandbox` does. A name
that no block defines stops the server at startup. A task that needs more than the selected provider offers (Compose
without `SupportsSandboxNetwork`, an offline verifier outside OpenSandbox and Docker) raises `ProviderCapabilityError`
at seed time: a terminal infrastructure failure that no retry repeats, with no sandbox started.

`/verify` also reports `partial_credit`: the fraction of reported tests that passed
(`num_tests_passed / num_tests_total`, so skipped tests count as not passed), never below the
official reward. Terminal-Bench 4.1 verifiers report their rewardkit criteria as these tests, so
4.1 values do not compare with 4.0 ones, which counted pytest cases. Without usable test counts it equals the official reward. `reward` stays the
official binary grade. When the official evaluation did not complete, both are 0, so a mean over
the same rows uses the same denominator for both. `evaluation_completed: false` and
`infrastructure_error` mark those rows, which are left out of the default aggregates unless
`count_failure_classes_as_zero` counts them.

## Non-root Compose services

`environment.compose_service_overrides` maps a short task name and a Compose service to a
[JSON merge patch](https://www.rfc-editor.org/rfc/rfc7396) for that service in the agent's
generated Compose YAML: mappings merge, other values replace, and `null` removes a setting.
As with `by_task`, a task name that the manifest lacks stops the server at startup, and a
service that the task's Compose file lacks fails the task at seed. The Terminal-Bench 4
profile uses it for two services that run as non-root users, with the
[Compose extensions](../../fern/versions/latest/pages/infrastructure/sandbox/compose.mdx):

- `medical-claims-processing`: `playwright-mcp` keeps `pwuser`, disables host-file
  injection with `x-sandbox.hosts: []`, and resolves `BROWSER_URL` to the workspace
  sandbox IP via `x-sandbox.resolve_environment`.
- `payments-pipeline-fix`: `kafka` keeps `appuser` and disables host-file injection.
  Its single-broker controller uses localhost; clients retain the `kafka` alias
  needed by the advertised listener.

```yaml
compose_service_overrides:
  medical-claims-processing:
    playwright-mcp:
      x-sandbox: {hosts: [], resolve_environment: [BROWSER_URL]}
      user: null
```

`user: null` makes these services use their image's default user, omitting the
redundant explicit `user` value copied from image metadata. This avoids the provider
attempting `su` from a non-root process to the same user. Terminal-Bench-Science's
profile patches its `protein-active-learning` `submission` service the same way; see the
[benchmark README](../../benchmarks/terminal_bench_science/README.md#protein-active-learning-submission).

These changes apply only to the generated runtime YAML. Pinned task packages,
other services, and verifier environments retain their original configuration.

## Shared EFS logs

The benchmark profile sets `environment.efs_logs_host_path` to
`/mnt/efs/data/shared`. Each episode creates a unique EFS directory with separate
agent and verifier subdirectories mounted read-write at `/logs`. The image's
default UID/GID owns its log root with mode `755`; workloads keep their original
execution user. This allows non-root images to initialize their log directories
and keeps root verifier reward-directory protections effective. Compose mounts
these logs in `main`; sidecar mounts and collection order remain unchanged.

A helper (`environment.efs_logs_init_image`, configured as `python:3.13-slim`)
initializes ownership and remains alive until both workloads are stopped. It
reuses the collected `/logs/artifacts` archive through EFS after agent teardown,
avoiding its upload from the resources host to the verifier. The archive is
checked against its collected digest, data-filtered, and repacked just as in the
host transfer. Exclusions and the local artifact manifest/files remain intact.
Overlapping artifact declarations and unavailable snapshots use the existing
ordered host restore. Agent logs, undeclared files, and agent-written reward
files do not leak into the fresh verifier role.

With split endpoints, a GPU requirement in either the agent or verifier environment
places the entire task on the GPU deployment, including CPU-only roles, Compose
sidecars, and storage helpers. Tasks without a GPU requirement use the CPU deployment.
Individual containers retain their declared resource requests; helpers do not request
GPUs. This keeps each task on one EFS share and network even when the endpoint pools
use different storage. An endpoint that explicitly
rejects the host mount with `VOLUME::HOST_PATH_NOT_ALLOWED` uses the original
filesystem/transfer lifecycle, recording `efs_logs_fallback` in diagnostics.
This preserves existing healthy GPU tasks on deployments without EFS support;
it does not fix non-root log creation on those deployments. Other provisioning
errors remain errors. Set `efs_logs_host_path: null` to disable EFS explicitly.

Normal completion, cancellation, and handled failures remove the owned EFS
directory after workload teardown and then destroy the helper. If workload
deletion fails, EFS data is retained to avoid deleting a live mount. Persistent
session records include the helper ID and exact EFS host path/subdirectory for
recovery. Provider TTL expires sandboxes after abrupt process death, but EFS data
requires separate cleanup in that case.
