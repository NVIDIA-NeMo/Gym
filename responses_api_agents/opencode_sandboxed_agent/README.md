# OpenCode Sandboxed Agent

> [!WARNING]
> **Deprecated.** `opencode_sandboxed_agent` runs each episode through its own legacy `/run` path, behind a
> `legacy_agent` environment server, and will be removed after the environment-server migration.
> Do not build new benchmarks, agents or configs on this harness. Where the resources server returns
> `sandbox_access`, switch to a session harness that its `allowed_agents` lists, under an environment server:
> [`opencode_agent`](../opencode_agent/README.md#environmentserver-sessions) where it is listed (Terminal Bench 2.1),
> otherwise another such as `pi_agent` or `codex_agent` (SWE-bench Pro). `vibench_agent`, which extends this agent,
> is replaced by `resources_servers/vibench/configs/vibench.yaml`, which runs `opencode_agent`.
>
> Some setups have no session path yet and stay on this agent until they do: the SWE resources servers that
> return only a `sandbox_handle` (such as `swebench`, `swe_gym` and `r2e_gym`) and the HLE search presets
> (`tool_servers`). Existing configs keep working; the agent logs a deprecation warning when it starts.

```bash
# In terminal 1
gym env start \
    --config responses_api_models/vllm_model/configs/vllm_model.yaml \
    --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
    --config responses_api_agents/opencode_sandboxed_agent/configs/opencode_sandboxed_agent.yaml \
    --config resources_servers/swebench/configs/swebench.yaml

# In terminal 2
python responses_api_agents/opencode_sandboxed_agent/client.py \
    +benchmark_jsonl=benchmarks/swebench/data/swebench_verified_benchmark.jsonl
```

## Prefetch OpenCode binary and upload to S3
`configs/opencode_sandboxed_agent.yaml` pins OpenCode 1.17.11; a config without `opencode_version` gets
`opencode_agent`'s default, now 1.19.6. A prefetched binary must be the configured release: setup checks
`opencode --version`.
```bash
curl -L https://opencode.ai/install -o opencode_install.sh

APP=opencode
archive_ext=".tar.gz"
os=linux
arch=x64
target="$os-$arch"
requested_version=1.17.11
filename="$APP-$target$archive_ext"
url="https://github.com/anomalyco/opencode/releases/download/v${requested_version}/$filename"
curl -L $url -o $filename
tar -xzf "$filename" -C "./"

aws s3 cp opencode_install.sh /path/to/folder/opencode/install.sh

aws s3 cp opencode /path/to/folder/opencode/$APP-$target

# Double check they are uploaded properly.
aws s3 ls /path/to/folder/opencode/
```

## Optional offline ripgrep

OpenCode's `glob` and `grep` tools also need ripgrep (`rg`). Without it, OpenCode
tries downloading from GitHub, which fails in network-restricted sandboxes.
Optionally set `local_ripgrep_binary_path` to a predownloaded, version-pinned
executable on each Gym agent-server host, for example
`/opt/gym-assets/ripgrep/15.1.0/rg`. Match the sandbox architecture/libc
(for Linux x86_64, the official musl build is portable) and verify its release
checksum before use. Gym uploads it through the sandbox file API and installs it
alongside OpenCode before execution; no sandbox internet access or root package
installation is needed. The default is `null`, preserving existing behavior.

## Per-row sandbox inputs

```yaml
sandbox_upload_roots: [/data/inputs]
sandbox_row_option_keys: [volumes]
```

```json
{"responses_create_params": {"input": "..."}, "sandbox_provider_options": {"volumes": [{"name": "task", "pvc": {"claimName": "task-a"}, "mountPath": "/mnt/task", "readOnly": true}]}, "sandbox_uploads": {"/work/in.csv": "/data/inputs/a.csv"}}
```

`sandbox_uploads` maps a sandbox path to a file on the agent server host, which must resolve under `sandbox_upload_roots` (empty roots refuse all; relative paths resolve from the agent server's directory). On OpenSandbox each upload must finish within `request_timeout_s`, so raise it for large files. Row `sandbox_provider_options` override `sandbox_config.provider_options` at creation only, only for top-level keys the operator lists in `sandbox_row_option_keys` (default empty: any row option is rejected; `network_policy` is also rejected when `network_access` is restricted), and are rejected for a sandbox supplied by the resources server. A listed key gives every row that provider option as is, for example host mounts through Docker `volumes` or `run_args`. A row value replaces the configured value of the same key; lists are not merged. With `network_access: model_only` or `model_and_tools`, a configured deny-default `network_policy` keeps its egress and gets the model/tool hosts appended; with the default `inherit` it is applied as written, so it must allow the model host itself. `opencode_provider_id` and `opencode_model_id` default to `nemo_gym` and `dummy_model`; `opencode_config` overrides must use `provider.<opencode_provider_id>.models.<opencode_model_id>`.

## Run controls

Options for long, unattended runs, used by the relay preset of [NL2RepoBench](../../benchmarks/nl2repobench/README.md)
(`benchmarks/nl2repobench/opencode_sandboxed_agent.yaml`). All of them are off by default, and with none set the command
line and behavior are unchanged.

```yaml
opencode_sandboxed_agent:
  responses_api_agents:
    opencode_sandboxed_agent:
      sandbox_timeout: 21600          # one time budget, seconds, for the first run and every resume
      idle_nudge:                     # continue a session that stops without a tool call
        text: "Continue until the task is complete."
        max_nudges: 3
        stop_on_text: "TASK_COMPLETE"   # the model's explicit "done"
        finish_instruction: "When you are finished, reply TASK_COMPLETE."
      stuck_detector: true            # end a run that loops
      opencode_data_home_in_tmp: true # images whose user has no writable home
      opencode_unset_proxy_env: true  # drop HTTP(S)_PROXY / ALL_PROXY before OpenCode starts
      require_opencode_runtime: true  # offline runs: refuse to start without a configured OpenCode runtime
      preinstalled_opencode: true     # (or remote_opencode_install_script_path + remote_opencode_binary_path)
```

- **`idle_nudge`.** After a run exits cleanly with time left and its last assistant turn made no tool call, the same
  session is continued with `text`, up to `max_nudges` times. `stop_on_text` ends it only when the reply ends with that
  text (trailing punctuation allowed), so a mention in the middle of a reply is not "done". The step cap
  (`agent.build.steps`) and `sandbox_timeout` are one budget across the first run and all resumes; a resume needs at least
  a minute left. Each resume is checked on its own output: it must print the completion marker and, when plugins are
  enabled, their receipts, or the row fails ungraded. A typed provider failure in the idle check or the resume is
  reported (ungraded, retried) and is not graded as a short clean run. `finish_instruction` is appended to the first
  prompt so the model knows how to finish from the first turn.
- **`stuck_detector`.** An OpenCode plugin adapted from OpenHands 0.56's `StuckDetector`
  ([source](https://github.com/OpenHands/OpenHands/blob/0.56.0/openhands/controller/stuck.py), commit
  `81f73ee91d4b4fb645b48ca99f1e559c6e058118`, MIT license). It ends a run whose root session loops; a looping subagent
  (`task`) session is left alone. The monologue scenario is checked between runs, before a nudge. The row's
  `opencode_stuck` names the scenario. It differs from OpenHands in one scenario: ten compactions in a row (OpenHands
  fires when any two of its last ten condensations are back to back), so this port fires less often. A run is refused
  (ungraded `opencode.plugin`) if the plugin's `[stuck_detector] loaded` line is missing, because OpenCode swallows plugin
  load failures.
- **`opencode_data_home_in_tmp`.** For task images whose user has no writable home: OpenCode's data, state, cache and
  config directories go under `/tmp`, for the run, every resume and every session command.
- **`opencode_unset_proxy_env`.** Task images can carry a builder's proxy settings that OpenCode would honor; this drops
  them before OpenCode starts, so enable it only for benchmarks whose agent commands have no internet anyway.
- **`require_opencode_runtime`.** Refuses to start when no OpenCode runtime is configured, instead of failing at the
  installer's download after the sandbox is seeded.
- **`report_agent_sandbox_oom`.** Runs setup and OpenCode as two commands, each with its own `sandbox_timeout` budget.
  When the provider reports the whole sandbox killed at its memory limit during the second command, the run returns a
  `failed` response of the failure kind `provider_oom_killed`, and `/run` passes it to the verifier without an OpenCode
  export. The response has the fields of
  [Report a sandbox killed at its memory limit](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#report-a-sandbox-killed-at-its-memory-limit).

## Offline scientific evaluation with OpenCode or Pi

The plain-named HLE and APEX Shortlist presets (`hle/opencode`, `hle/opencode_search`, `hle/pi`, `hle/pi_search`,
`apex_shortlist/opencode`, `apex_shortlist/pi`) run `opencode_agent` and `pi_agent` sessions instead; this section
describes their `*_legacy_agent` presets, and the benchmark READMEs list what differs.

The dedicated `opencode_sandboxed_agent` and `pi_sandboxed_agent` run their native
CLIs inside a provider-managed sandbox. Gym stays on the host: it provisions the
sandbox, routes model requests, seeds authenticated MCP tools, collects transcripts,
and calls the existing verifier. No Gym installation is needed inside the sandbox.

For benchmark selection, prompts, and repeat counts, see the
[HLE](../../benchmarks/hle/README.md#sandboxed-agents) and
[APEX Shortlist](../../benchmarks/apex_shortlist/README.md#sandboxed-agents) instructions.

Set `OPENCODE_SANDBOX_IMAGE` or `PI_SANDBOX_IMAGE` to your validated image digest,
plus `OPENSANDBOX_DOMAIN` and `OPENSANDBOX_API_KEY` for your assigned sandbox API.
Set `OPENCODE_ARTIFACTS_DIR` or `PI_ARTIFACTS_DIR` to durable host storage.
Search additionally reads `TAVILY_API_KEY`, accepting either one key or a
comma-separated pool. Provider credentials remain on the host; the sandbox receives
only per-session Gym MCP headers. See [Tavily search](../../fern/versions/latest/pages/infrastructure/tavily-search.mdx)
for exclusions, retry limits, and the source-only search response contract.

```bash
gym eval run --benchmark hle/pi_search_legacy_agent --model-type vllm_model --split benchmark \
    --output results/hle_pi_search_legacy_agent.jsonl
```

The presets use 512 concurrent requests per agent worker, 2 CPUs and 8 GiB per
sandbox, four-hour execution/TTL limits, and 20-minute readiness limits. Collection
concurrency controls how many requests actually arrive across workers. Align proxy
and rollout timeouts with the four-hour execution limit. Native
OpenCode runs at most 400 steps and disables background titles. Pi caps each Bash
call at 120 seconds while preserving shorter positive model-specified deadlines;
invalid or nonpositive deadlines use the configured cap. Both
presets disable compaction and use `output_token_policy: remaining_context` to
omit a fixed output-token request. Configure the inference server for the intended
262,144-token context; the hook cannot recover history already exceeding it or
remove a server-side default output cap.

OpenCode also accepts `opencode_model_call_timeout` in milliseconds for each model
request. The general-purpose OpenCode config defaults to one hour; these benchmark
presets leave it unset, so the sandbox execution budget bounds the run. The stream
idle timeout follows `sandbox_timeout`.

Native agent prompts receive only a short note about network availability and the
preinstalled scientific tools at `/opt/science/README.md`. The search variants
mention Tavily explicitly. OpenCode accepts its existing single-user-turn input
contract, text or one `input_text` part plus any number of `input_image` data URIs
(PNG, JPEG, GIF or WebP): each image is decoded on the host, uploaded to
`/tmp/nemo-gym-attachments/` in the sandbox and attached with `opencode run -f`, and
OpenCode's Read tool turns it into an `image_url` part of the first model call; the
`detail` field is not transmitted. For such a turn the generated OpenCode config also
declares the model's `modalities.input` as text and image, without which OpenCode
replaces every image with an "ERROR: Cannot read ... (this model does not support
image input)" text, and lifts OpenCode's `attachment.image` limits (2000 px on a side,
5 MiB of base64), below which OpenCode otherwise downscales and re-encodes the image
(PNG, else JPEG at quality 80 down to 40) whenever its bundled resizer loads; the model
therefore receives the caller's bytes. Set `opencode_config.attachment.image.max_width`,
`max_height` or `max_base64_bytes` to restore a limit (`auto_resize: false` is not that
knob: it fails the turn on an oversized image instead). A text-only turn leaves the
declaration, the limits, and the launch command exactly as before. Remote image URLs and other formats fail the row
before anything runs, since the sandbox has no internet and OpenCode cannot show them.
`opencode_attachment_count` on each row records how many images were attached. Pi also
combines supplied system/developer messages with its native prompt.

Restricted network policies require OpenSandbox. Python-only allows the Gym model
host; search additionally allows the Gym tool host. Other destinations are denied,
except egress already allowed by a configured deny-default `network_policy`, which is kept.
The allowlist permits **all ports and paths on each allowed host**. If model, tool,
head, or verifier services share a host, the sandbox may reach those services too;
this policy alone does not isolate privileged Gym APIs. Deploy on appropriately
isolated hosts when that separation is required. An isolated gateway enforcing
per-session routes is outside this adapter's scope.

Restricted modes reject loopback and wildcard service addresses. Set
`use_absolute_ip: true` (enabled by these presets) or configure an explicit
sandbox-reachable bind address for each model/tool server before starting Gym; changing an advertised URL does
not change the server's listening interface. Inherited networking preserves
loopback addresses for host-network Docker deployments. Remote sandboxes still
require endpoints reachable from their network.
Resource-owned sandboxes cannot be used with a restricted policy because the agent
cannot verify their existing policy. Direct unseeded `/v1/responses` is unsupported
for Pi, and OpenCode requires `/run` when tool servers are configured.

Generation receipts and native logs are written before grading. OpenCode includes
native turns in top-level `ng_trajectory`; Pi preserves its native event stream,
per-event timing, response tool calls, and agent observations. Completed execution
failures receive zero reward when `execution_failure_reward_zero` is enabled.
A terminal token-limit stop is also an execution failure: the benchmark presets
score it zero even if the partial answer is correct. The returned response is
marked `incomplete` with reason `max_output_tokens`, and retains the partial output
for inspection. This changes OpenCode's previous behavior of grading truncated
answers, and makes Pi's zero-score behavior independent of observation collection.
Both adapters label provider-reported timeouts as `timeout`, including exit code
124 when no provider error type is supplied.
The adapter verifies an empty output to obtain the resource's native score fields,
so failed attempts remain in metrics such as APEX symbolic pass@1. The verifier
must score empty output as an unmasked zero; incompatible verifiers fail the
request. The returned result and generation receipt retain the original output
for inspection. This replaces the previous zero-reward shortcut, which omitted
resource-specific fields and could inflate native aggregate metrics.

Failure to initialize configured Gym MCP tools is a setup failure: neither agent
continues silently without those tools. Setup, transcript export, and judge
failures propagate as request failures; use Gym's failure sidecar to continue unrelated rows and account for those missing rows
when reporting coverage. Export failure propagation is stricter than the previous
OpenCode adapter's best-effort empty result. Configured OpenCode overrides are deep
merged; prefer `permission` over legacy `tools`, whose native precedence can
otherwise defeat permission denies.

`sandbox_config.files` maps remote paths to text contents, not local filenames.
Image, working directory, and entrypoint are configurable. Request temperature
and top-p are forwarded to OpenCode's build agent.

### Reproducible offline images

Build OpenCode's scientific base from
`responses_api_agents/opencode_sandboxed_agent/offline_science_image`:

```bash
docker build --platform linux/amd64 -t gym-opencode-science:local \
  responses_api_agents/opencode_sandboxed_agent/offline_science_image
```

It includes OpenCode 1.17.11 and its preinstalled plugin dependency, Python 3.13.14
scientific packages, SageMath 10.8 with its own Python 3.13.14 environment, and
Lean/Mathlib 4.34.0. Tool use instructions and dependency provenance are included. See the
[image README](offline_science_image/README.md)
for dependency updates and offline validation.
The Dockerfile pins downloads and image digests, and package locks pin transitive
dependencies. Builds need network access; sandbox startup performs no package installs.

For `benchmarks/hle_diamond/opencode_reference.yaml` build the reference image instead
(`OPENCODE_REFERENCE_SANDBOX_IMAGE`): upstream's Python 3.11.16 with its twelve pinned packages, a
shell and the same OpenCode 1.17.11 install, nothing else. See the
[reference image README](hle_reference_image/README.md) for the protocol source and verification.

```bash
docker build --platform linux/amd64 -t gym-opencode-hle-reference:local \
  responses_api_agents/opencode_sandboxed_agent/hle_reference_image
```

Pi adds Node 22.23.2 and Pi 1.5.2 in a small layer:

```bash
docker build --platform linux/amd64 \
  --build-arg SCIENCE_IMAGE=gym-opencode-science:local \
  -t gym-pi-science:local \
  responses_api_agents/pi_sandboxed_agent/offline_science_image
```

Use an immutable base digest for published deployments. No API credentials, model
checkpoints, benchmark questions or reference answers belong in either image.
Validate real Python and MCP rollouts, network isolation, and sandbox cleanup before
promoting a new image.
