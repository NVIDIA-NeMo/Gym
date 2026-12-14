# MCP-Atlas Resources Server

[MCP-Atlas](https://arxiv.org/abs/2602.00933) (Scale AI) measures multi-step tool use against real MCP servers.
This server runs the public set (500 tasks, [`ScaleAI/MCP-Atlas`](https://huggingface.co/datasets/ScaleAI/MCP-Atlas)
at revision `8c563b55`) with the servers of the upstream agent-environment image
(`ghcr.io/scaleapi/mcp-atlas:1.2.7`, [scaleapi/mcp-atlas](https://github.com/scaleapi/mcp-atlas)).

## How it is measured

- **Tools.** Each task offers the model its `ENABLED_TOOLS` (7 to 37 tools from 2 to 11 servers), with the schemas
  the image serves (`tool_catalog.json`). Tools of servers the image does not ship are dropped, as upstream does.
- **Sandbox.** Every rollout gets a private agent-environment sandbox that serves only the task's servers, so
  stateful servers (filesystem, memory, git, desktop-commander) start clean. Tool calls go to its `/call-tool`
  on sandbox-local loopback through the host's OpenSandbox exec connection, with no declared MCP port and
  caching off. This transport alone does not establish outbound network isolation. Except for configuration
  failures described below, a tool error reaches the model as the sandbox's error text and an empty result
  as `success`. Bridge/provider transport timeouts are infrastructure failures, except a program that outruns
  the deadline in a working sandbox (see [Who failed](#who-failed)).
- **Limits.** 256 model turns (`max_steps`, the upstream harness default; reference runs of the credentialed
  benchmark used 100, so override `max_steps` to compare with them) and 100 tool calls; calls past the 100th
  return an error that asks for the final answer. The [pinned upstream evaluation driver](https://github.com/scaleapi/mcp-atlas/blob/5c11ac44e96d31b91b92a0affad5f2648255907a/run_eval.py#L344-L345)
  uses a default 1800 s per-task request deadline and records a timeout as an `ERROR` response. This
  resources server sets no per-task wall-clock deadline. Each tool call gets `tool_call_timeout_s`, 60 s by
  default, the [upstream harness's per-call deadline](https://github.com/scaleapi/mcp-atlas/blob/5c11ac44e96d31b91b92a0affad5f2648255907a/services/agent-harness/src/config.ts#L25).
  The tools enforce no execution limit of their own, so this is what ends a call to a program that never
  finishes. The per-call deadline and sandbox TTL do not enforce the upstream task deadline.
- **Concurrency.** Tool calls within one rollout are serialized under its session lock. Verification waits
  for the active call; a close or a retirement ends it instead (the model-visible result is an error and the
  rollout is masked), so an abandoned episode frees its sandbox without waiting for the bridge deadline. A
  close naming another episode than the one that seeded the session is refused with HTTP 409.
  `tool_call_timeout_s` is a fresh per-call deadline for the tool's reply (60 s by default); the provider
  gets 10 s more to deliver the request, cancellation cleanup can add delay, and the sandbox's
  remaining TTL can expire earlier. Different rollouts can run concurrently.
- **Answer.** The final answer is the last assistant message with non-empty text.
- **Judge.** Each ground-truth claim is judged on its own against the final answer only, with upstream's
  `score_claims.py` prompt, structured output and temperature 0. The default judge is
  `gemini-3.1-pro-preview` (the upstream default) on Google's OpenAI-compatible endpoint. Set
  `mcp_atlas_judge_api_key`, and `mcp_atlas_judge_base_url` / `mcp_atlas_judge_model_name` to use another endpoint.
- **Score.** A claim scores 1 / 0.5 / 0 (fulfilled / partially / not). `coverage` is the mean, rounded to three
  places. `reward` is 1 when coverage is at least 0.75, so `mean/reward` is the upstream pass rate.
  `passed`, `passed_at_0_50` and `coverage` are also reported. An empty answer, or one that starts with
  `ERROR:`, scores 0 without a judge call.
- **Reward mode.** `reward_mode: pass` (the default) gives the reward above. `reward_mode: coverage` makes
  `reward` the coverage itself, a graded signal for training; `mean/reward` is then mean coverage, not the pass
  rate. Every scored verify response records `reward_mode` and `passed`, so a report can tell the two apart and
  read the pass rate from `mean/passed` in either mode. A row masked because the judge gave no readable verdict
  has neither field: it was not measured, so a report must skip it rather than read it as a failed task.

## Backends

The resources server owns the session bookkeeping, the tool allowlist and call budget, the judge, the reward
and the masking policy. The system that serves a task's tools is a **backend** (`backends/`), selected by the
`backend` config key. The public tree ships one, the default:

| Backend | Tools run against | Rows |
|---|---|---|
| `scale_live` | One sandbox of the upstream agent-environment image per rollout, serving only the task's MCP servers against live third-party services with the operator's credentials (the rest of this README). | `benchmarks/mcp_atlas/prepare.py` and `data/example.jsonl` |

The backend's name is explicit everywhere: a prepared row carries `verifier_metadata.backend` (and
`backend_metadata`, fields only that backend reads; empty for `scale_live`), every verify response reports
`backend` and a `provenance` record that starts with it, and `gym eval reverify` reuses the saved record.
A server refuses a seed or a saved row prepared for another backend with HTTP 422, and an unknown `backend`
name stops startup with the list of available names. A deployment adds a backend by registering a class that
implements `backends/base.py` (`register_backend`, or a module of the `backends` package named after the
backend that registers it on import) and selects it with `backend: <name>`; its own settings go in
`backend_options`, which `scale_live` requires to be empty because it reads the `sandbox_*` fields.

`scale_live` also counts replies of services a deployment's egress may be unable to reach (`ddg-search`
answering `No results were found`, `osm-mcp-server` unable to reach `overpass-api.de`) in
`provenance.known_unavailable`. Those replies are tool results the model saw: the row is scored and never
masked, as upstream does, and the counter lets a report label the affected rows without rescanning trajectories.

## Who failed

The verify response records `mask_sample` and `failure_kind` to separate environment failures from
model outcomes:

| `failure_kind` | Meaning | Masked |
|---|---|---|
| `mcp_atlas:sandbox_start_failed` | The sandbox did not start or never became healthy. | always |
| `mcp_atlas:sandbox_unreachable` | A bridge/provider request failed, or exceeded its transport deadline without evidence that a model-written program caused it. | always |
| `mcp_atlas:tools_missing` | A server of the task did not come up, so some task tools were missing. | always |
| `mcp_atlas:session_lost` | Verify found no seeded session. | always |
| `mcp_atlas:service_error` | A service answered with a quota, rate-limit, TLS or server error. | if `mask_service_errors` |
| `mcp_atlas:tool_timeout` | A timeout marker saved by an earlier server version. | if `mask_service_errors` |
| `judge_failed` | A judge call failed, or `judge_max_attempts` calls gave no readable verdict for a claim (set by Gym's `judge_failsafe`; upstream scores such a claim 0). | always |

Recognized authentication failures from credentialed, enabled services on trusted startup or tool-error
paths are configuration failures. The resources server's tool route returns HTTP 422 with
`detail: "MCP-Atlas authentication failed for <tool_name>; check credentials/scopes. The environment is unavailable; give your final answer."`.
The affected session does not make further upstream tool calls or judge its answer, and verification
rejects it without producing a reward or masked result. An ordinary closed or lost session instead
returns a masked `session_lost` result; closing an authentication-rejected session does not erase its
rejection during the configured close retry window. HTTP 422 is a resource-boundary signal. Simple Agent
presents the tool's 422 body to the model as tool output and may continue model turns; the later `/verify`
422, or a `/seed_session` 422 before any model turn, ends the episode in the `single_agent_turn_legacy`
Environment Server as an environment-server failure: the row is recorded ungraded in the failures sidecar
and dropped from the score, and collection continues. Inspect that evidence and fix the credentials/scopes
before using results.

Successful HTTP 200 tool content is opaque data: text resembling an authentication or service error is
not evidence of failure. Tools that need no credentials cannot establish a service-credential failure.
On tool calls to a credentialed, enabled service, a trusted HTTP 401 is an authentication failure. A bare
HTTP 403 or `Forbidden` diagnostic remains a service failure unless it provides explicit credential or
scope evidence.
Recognized GitHub primary or secondary rate-limit diagnostics with HTTP 403 remain `service_error` outcomes,
subject to `mask_service_errors`, rather than credential rejections.
During startup, a 403 without credential/scope evidence does not establish an authentication failure.
If health or tool listing cannot become ready, it remains a masked `sandbox_start_failed` outcome.

An API can report an auth or quota failure inside HTTP 200 content without setting the MCP error flag.
Such content is not automatically rejected or masked. Before benchmark scoring, make a known-good call
to every credentialed service used by the task set and capture its actual success and error formats
without credential values.

An execution-deadline error actually returned by an MCP tool for model-written code remains a model
observation and is scored normally. Returned errors from `calculator`, `cli-mcp-server`,
`desktop-commander`, `filesystem`, `git`, `memory`, `mcp-code-executor` and `mcp-server-code-runner` are
also scored, even when their text says `Client failed to connect` or `session was closed`: model code
and files can produce arbitrary text. An actual bridge or provider transport timeout is instead
`mcp_atlas:sandbox_unreachable`, an infrastructure failure, with one exception, for the tools that run a
model-written program or command and wait for it: `cli-mcp-server_run_command`,
`desktop-commander_start_process`, `desktop-commander_interact_with_process`,
`mcp-code-executor_execute_code`, `mcp-code-executor_execute_code_file` and
`mcp-server-code-runner_run-code`. It applies when three things hold. The request reached the tool's server
and no reply came within `tool_call_timeout_s`; where requests go through the provider's `exec`, that is
reported from inside the sandbox, and a call the host's own deadline ends, up to 10 s later, may have
stalled before the tool ran and does not count. The sandbox still
answers the provider's `exec` probe. And its server's `/health` answers HTTP 200 with
`health_and_client_connection_ok`. Then the environment was working and the model's own program or command
outran the deadline, for example code that waits on its standard input, which these tools leave open. That rollout
records `program_deadline_exceeded` in `service_errors`, the model sees `Tool call timed out after 60s` and
can go on, and the rollout is scored without a `failure_kind`, as the
[upstream harness](https://github.com/scaleapi/mcp-atlas/blob/5c11ac44e96d31b91b92a0affad5f2648255907a/services/agent-harness/src/mcp-agent/helpers/mcp-client/sandbox-client.ts#L293-L299)
returns a timed-out call to the model as a tool error. The program is left running in the sandbox, as
upstream leaves it. A probe that fails or cannot tell, a failed health check, a shared development
environment, and a deadline on any other tool, including the other tools of those servers, stay
`mcp_atlas:sandbox_unreachable`. A legacy saved `tool_timeout` marker does not
establish that a model program timed out; it retains its historical service-failure masking policy.
Calling a program tool before a transport failure does not by itself establish that the program caused the
failure: provider loss, sandbox TTL expiry and a terminated bridge can report the same error. So after a
transport failure `scale_live` asks the provider: when the model has called a tool of `cli-mcp-server`,
`desktop-commander`, `mcp-code-executor` or `mcp-server-code-runner` in this rollout, the sandbox still
answers an `exec` probe, and its server's port refuses a `/health` connection, the environment was ended
from inside. That
rollout records `environment_destroyed` in `service_errors` and `provenance`, the model sees
`Error: tool call failed: ...` as upstream's harness would feed back, and the rollout is scored without a
`failure_kind`, so breaking the environment is not a way out of a zero. A probe the provider fails, a server that still answers (a transient
transport error), a
shared development environment, and a rollout with no program or command call stay
`mcp_atlas:sandbox_unreachable`. Returned errors with a recognized leading connection/session diagnostic
from servers outside the local-tool list remain `service_error`, masked when `mask_service_errors` is set;
returned errors from the listed local tools are still scored, for example a returned connection error from
`memory` or `filesystem` is a model observation.
`service_errors` in a scored verify response lists its recorded failures. The same record, with
`tool_calls` and `provenance`, is saved under `mcp_atlas_environment`, the one field `gym eval reverify`
forwards: it recomputes the score and mask from it, preserving that attribution. A row with no usable
ground-truth claims is rejected at seed and at verify with HTTP 422, rather than scored 0.

### Check rollouts before publishing

Before committing genuine rollout artifacts, use the service credential values used for collection,
provided through approved environment configuration, and scan every JSONL file being published. This
includes rollout, failure and materialized-input sidecars. For a dedicated output directory, run from
the repository root:

```bash
python -m resources_servers.mcp_atlas.validate_rollouts results/mcp_atlas/*.jsonl
```

The scanner checks raw JSONL and decoded JSON strings for exact nonblank service credential values.
It reports only file/line locations, credential names and counts, never values or surrounding text.
It exits 1 for a match and 2 for missing or malformed inputs. A successful scan reports how many
credential values were checked. Zero checked values is legitimate for a task set using only key-free
services, but does not establish that credential values are absent from artifacts. Confirm the count
matches the actual configured services. This check does not detect arbitrary encoded exfiltration or
replace credential scoping and enforced network isolation. Run it on the actual artifacts; absent or
synthetic example rollouts do not establish publication readiness.

## Setup

The current integration is pending validation. The five Slack schemas match the pinned package and upstream
export (see Licensing). An authenticated runtime listing, working Slack credentials and the seeded workspace
still need validation. The OpenSandbox transport and policy configuration require real deployment and
rollout validation.
Collect and inspect five genuine example rollouts with a model before treating the integration as validated.
An evaluated Python tool must be unable to reach other rollouts or the NeMo Gym control plane. See the
[evaluation tutorial](https://docs.nvidia.com/nemo/gym/main/tutorials/evaluation-tutorials/mcp-atlas).

1. Include the approved OpenSandbox provider config and set `sandbox_image` to the OCI reference
   `ghcr.io/scaleapi/mcp-atlas:1.2.7` (or an approved deployment rewrite of it). The benchmark config includes
   `nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml` and selects its named `sandbox` block.
   Provider credentials stay in the host client. Validate image architecture, user permissions, `/root`
   tool/config access and writable private `/tmp` on the actual deployment before using this path.
2. Verify that the deployment enforces network policies. The OpenSandbox provider block declares it by
   default (`networking.enforces_network_policy: true`); set it to `false` for a deployment that does not.
   With `false` the server refuses to start for scoring, before any sandbox is allocated: a policy the
   provider does not enforce is not a boundary between evaluated programs, other rollouts and Gym's control
   endpoints. Only `sandbox_development_mode: true` runs on such a deployment, and such runs must not
   produce scores.
   Supply an operator-reviewed `sandbox_options.network_policy` with explicit `defaultAction: deny`.
   The server rejects policy fields the installed SDK silently drops or changes, including unsupported
   port restrictions. Configure the full policy through `mcp_atlas_sandbox_options`; no external-service
   allowlist is invented here. Required task services and bootstrap hosts must work under the same policy.
   A policy request is not enforcement evidence: verify IP-level filtering (DNS-only filtering is
   insufficient), peer/host/Gym/provider/metadata protection, IPv6 handling and protected policy-management
   access from evaluated code. Prove this with concurrent A/B private-marker tests and host-proxy positive
   controls before benchmark scoring. No network or isolation acceptance is claimed by unit tests.
3. Export the service credentials under the upstream names (`service_env_names`, for example `EXA_API_KEY`,
   `GITHUB_TOKEN`, `NOTION_TOKEN`). Each sandbox receives only known service credentials required by its
   `ENABLED_SERVERS`; unrelated known credential names are removed even when supplied through `sandbox_env`.
   At startup the server reads the datasets declared for it, resolving relative paths through Gym's
   component search roots (`NEMO_GYM_EXTRA_ROOTS` or `--search-dir`, the current directory, the install
   root), and fails fast when a credential their servers need is missing. A dataset it cannot find or read
   is logged with `checked at seed time` and left to the seed, which rejects the task with HTTP 422 before
   any sandbox is allocated.
   Missing credentials fail startup with `CredentialConfigurationError`; at each seed, missing credentials,
   unknown server names or an empty server list reject the seed with HTTP 422 before provider allocation.
   Recognized authentication failures
   in health or tool listing also reject configuration after sandbox cleanup, rather than becoming masked
   startup failures.
   Nonblank values establish presence, not valid scopes or account state.
   411 of the 500 ground-truth trajectories call at least one key-gated server; five servers (Airtable,
   Google Calendar, Notion, MongoDB, Slack) also need the upstream `data_exports/` seeded into the accounts.
   Keep management, model and judge credentials host-side; do not put them in `sandbox_env`.
4. Allow the task's service endpoints and any bootstrap hosts needed when a server misses its image cache.
   `sandbox_files` pins package resolution to the image date (2026-07-17). OpenSandbox defaults preserve
   the image's private uv/npm caches; Apptainer development keeps writable scratch caches. An explicit
   `sandbox_files` mapping replaces these defaults, including an empty mapping.

`sandbox_ttl_s` is passed to the provider and controls the in-process idle reaper. Verify the deployment's
TTL behavior. Shutdown reports failed stops and propagates the error, retaining ownership for a later
cleanup retry while the process is alive. If cleanup cannot finish before process exit, an operator must
inspect and stop the remaining instances.

### Development transports

The explicit `configs/mcp_atlas_apptainer_development.yaml` selects Apptainer and
`sandbox_development_mode: true`. Build a local SIF with readable/writable image paths:

```bash
apptainer build --sandbox mcp-atlas docker://ghcr.io/scaleapi/mcp-atlas:1.2.7
chmod -R a+rX mcp-atlas && chmod -R a+rwX mcp-atlas/root mcp-atlas/data mcp-atlas/agent-environment
apptainer build mcp-atlas-1.2.7-nonroot.sif mcp-atlas
```

Set `sandbox_image` to that file. The component requires `--cleanenv`/`-e` or `--containall`/`-C` on both
instance-start and exec paths, including custom provider configurations. Externally inherited
`APPTAINERENV_` and `SINGULARITYENV_` variables are rejected: unset them before starting this server.
Raw `--env`/`--env-file` options in `create.extra_start_args` or `exec.extra_exec_args` are also rejected.
Set workload values through `sandbox_env` so task credential scoping applies; the provider's internal
environment file generated from `SandboxSpec.env` is retained. These guards constrain environment
forwarding; they do not establish isolation.
The provider shares host networking, so separate filesystems/ports are not a scoring boundary. Apptainer
does not enforce provider `ttl_s`; an exited host process can leave instances requiring operator cleanup.

For development, `sandbox_base_url` points at one running agent-environment
(`docker run -p 1984:1984 --env-file .env ghcr.io/scaleapi/mcp-atlas:1.2.7`). Every rollout then shares it, so
stateful servers leak between tasks. This also requires `sandbox_development_mode: true`. Neither
development transport may be used for benchmark scores.

## Differences from upstream

- The upstream harness stops at the 100th tool call; here the model gets an error and may still answer.
- The upstream evaluation driver's default per-task request deadline is 1800 s (linked above); this
  resources server sets no per-task wall-clock deadline.
- The upstream harness returns every timed-out tool call to the model and scores the task. Here that holds
  for a tool that runs a model-written program or command, when the call reached it and the sandbox is
  healthy afterwards; any other timed-out call is masked as `mcp_atlas:sandbox_unreachable`.
- Recognized service-authentication failures reject configuration before judging, instead of becoming
  scored model observations or masked service failures.
- Upstream feeds every tool failure back to the model and scores the task, including a sandbox that
  stopped answering. Here a bridge/provider deadline or a loss the provider reports is an infrastructure
  failure and masked; a server ended from inside after a program or command tool is scored as upstream
  does. An error returned by a tool for a model's program remains scored; real package deadline behavior
  still needs qualification before protocol comparisons.
- Upstream counts a claim whose judge call fails 8 times as not fulfilled; here the rollout is masked.

## Licensing

The claim-normalization rules in `benchmarks/mcp_atlas/prepare.py` and the prompt, verdict schema and scoring
rules in `verifier.py` are adapted from
[`services/scoring/score_claims.py`](https://github.com/scaleapi/mcp-atlas/blob/5c11ac44e96d31b91b92a0affad5f2648255907a/services/scoring/score_claims.py)
at upstream revision `5c11ac44e96d31b91b92a0affad5f2648255907a`, under the
[MIT license](https://github.com/scaleapi/mcp-atlas/blob/5c11ac44e96d31b91b92a0affad5f2648255907a/LICENSE),
Copyright (c) 2026 Scale. Those files retain the MIT notice; NVIDIA modifications and the local NeMo Gym
integration are Apache-2.0. The component and source-to-file mapping are recorded in
[`ATTRIBUTIONS.md`](../../ATTRIBUTIONS.md#mcp-atlas).

The server-to-credential-name registry in `credentials.py` is derived from upstream's
[`mcp_server_template.json`](https://github.com/scaleapi/mcp-atlas/blob/5c11ac44e96d31b91b92a0affad5f2648255907a/services/agent-environment/src/agent_environment/mcp_server_template.json)
at the same revision, under MIT, Copyright (c) 2026 Scale. The file retains that notice; credential
validation, per-task scoping and dataset preflight are independently implemented NVIDIA modifications.

The public dataset and the example tasks are from Scale AI's
[`ScaleAI/MCP-Atlas`](https://huggingface.co/datasets/ScaleAI/MCP-Atlas/tree/8c563b55d7c967755f474299848049834d624617)
at revision `8c563b55d7c967755f474299848049834d624617`, under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Preparation changes the row format, extracts and
normalizes the claims, and selects the image-supported tool schemas. These are changes to the data's
representation; they do not change its attribution or license. `tool_catalog.json` records the image from
which its MCP schemas were exported. Its 5 `slack_*` schemas are copied from the upstream README's
[list-tools export](https://gist.githubusercontent.com/geobio/d0272d41ea395376233f1617a3988860/raw/4444343be47c0874fd19631b20caf2738b0168a4/list-tools.json)
(Gist revision `3c562bd9468516a1d80dfadfc8a4dc1e24ed967a`, SHA-256
`ca173815297dece47eb5384b53b9f6b77ad3e74987751e9000cf7ef0aa32fea5`), keeping only `name`, `description` and
`inputSchema`. They are the static tool definitions of `slack-mcp-server@1.1.23`, the version the image pins
([korotovsky/slack-mcp-server](https://github.com/korotovsky/slack-mcp-server/blob/21eaf72a3be33e7f3fd44c61a07645bedc376ff4/pkg/server/server.go)
at `21eaf72a3be33e7f3fd44c61a07645bedc376ff4`, MIT, Copyright (c) 2025 Dmitrii Korotovskii), which registers
the same five tools with matching parameters, types and required fields. The catalog header retains the
source revision and full MIT notice. The image and its installed services are external runtime dependencies.
