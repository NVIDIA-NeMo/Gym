# DeepSWE

This resources server implements the DeepSWE v1.1 two-environment evaluation contract. The coding agent works in
one sandbox; its final workspace patch is graded by the canonical DeepSWE verifier in a fresh sandbox based on the
same task image.

## Prepare pinned task assets

```bash
python -m resources_servers.deepswe.prepare \
  --source-dir /path/to/deep-swe
```

Preparation also downloads the pinned ripgrep executable that OpenCode needs into
`resources_servers/deepswe/data/cache/opencode-runtime/rg` and checks its digest. With `--no-download`, preparation
uses no network: place the pinned `rg` at that path first, or preparation stops with an error naming the missing or
differing file.

The preparation step copies each immutable, versioned upstream image reference from the pinned task definition into
the Gym JSONL alongside the instruction and task ID. The resources server rejects a row whose image differs from its
pinned task definition, and both the agent and fresh verifier consume that same image. Test assets and oracle patches
remain in the resources server's gitignored control-plane cache.

Task definitions are parsed with a narrow local adapter for the pinned Pier 0.3.1 task schema, without installing
Pier's unrelated agent/model-provider stack. Agent and verifier CPU, memory, and storage requests are resolved
independently from their corresponding `task.toml` environment sections. By default, Gym requests twice the task's
declared CPU and memory for each sandbox while preserving its storage request. The `task_cpu_multiplier` and
`task_memory_multiplier` resources-server settings can override that scaling; explicit `sandbox_config.resources`
values take final precedence.

A verifier attempt that produces no verdict (no `reward.json`, or a verifier sandbox that could not be created or
run) is run again on a fresh sandbox with the same collected patch, at most `inconclusive_verification_retries`
(default 2) more times; the response records `verification_attempts` and the reason of each inconclusive attempt. A
malformed verdict, a timeout and a conclusive result are not run again, and a patch that breaks the test script stays
an inconclusive, masked result after the bound as before.

Tests that GNU `timeout` stops at the task's limit (`verifier.timeout_sec`) inside the verifier sandbox on the model's
patch are a confirmed deadline: the failure kind `deepswe:test_deadline`, classified as the model's, at the
`verification` stage. This server's default for that kind is `count_as_zero`, so the patch scores 0
(`verifier_timeout_s` records the limit). The default gives way to what the deployment writes: an explicit
`outcome_policy.by_stage.verification.default_action: fail` (or `by_failure_class.model: fail`) leaves the deadline
ungraded and masked, and a rule `by_failure_kind.deepswe:test_deadline` decides it over everything (`count_as_zero` or
`fail`; `retry` is refused at load, since a confirmed deadline is never run again). A `retry` as the stage's default
is for inconclusive attempts and does not apply to the deadline. `count_as_zero` is accepted only for the deadline's
own rule: the other verification rules also decide inconclusive attempts. The applied action and classification are
saved with the result (`failure_outcome_action`, `failure_outcome_attribution`). A timeout reported only by the
sandbox provider, and a golden patch past the limit, stay inconclusive.

A verifier sandbox that the provider confirms OOM-killed after it started is an inconclusive attempt like any other
sandbox loss: it is run again within the bound, and when every attempt ends that way the result stays ungraded and
masked, attributed to the evaluation. A deployment that reads that outcome as the tests exhausting the sandbox's
memory on the model's patch (`task_memory_multiplier` times the task's memory) can count it instead with the rule
`outcome_policy.by_stage.verification.by_failure_kind.deepswe:test_memory_limit: count_as_zero`: the patch then scores
0 with the failure kind `deepswe:test_memory_limit`, classified as the model's. The rule applies only when every
attempt of the bound was such a kill; a kill before the sandbox was assigned, a mix with other inconclusive
attempts, and a golden patch stay ungraded. `fail` for that kind is the default written out, and `retry` is refused
at load.

## Oracle checkpoint

Start the resources server with golden-patch mode enabled:

```bash
gym env start \
  --config resources_servers/deepswe/configs/deepswe.yaml \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  +deepswe_resources_server.resources_servers.deepswe.is_verifying_golden_patch=true
```

Then run all 113 oracle patches from another terminal:

```bash
python resources_servers/deepswe/validate_golden.py +concurrency=113
```

## Run OpenCode rollouts

`benchmarks/deepswe/opencode.yaml` runs `opencode_agent` through the `single_agent_turn` Environment Server, routed by the `deepswe` taskset.
For each row the Environment Server seeds this resources server, which starts the agent sandbox and lends it to the
agent as `sandbox_access`. It then opens an OpenCode session in that sandbox, runs the task prompt within a
three-hour budget, and closes the agent session, which stops OpenCode's processes and captures its transcript.
Finally it calls verify and closes the resources session, which stops the agent sandbox if verify has not.

The agent sandbox has no internet access, so the pinned OpenCode runtime cannot be downloaded into it. Set
`sandbox_executable_path` to an OpenCode 1.17.11 binary already inside the sandbox, for example on a read-only mount,
and `sandbox_executable_sha256` to its digest; session setup refuses any other file.
`benchmarks/nemotron_3.5_super/sandbox_utils.yaml` does this for its mounted copy. The benchmark stages ripgrep
itself: `prepare.py` downloads ripgrep 15.1.0 (x86_64 musl) and checks its digest, the resources server copies it into
each agent sandbox (`agent_ripgrep_path`), and the agent pins that copy (`sandbox_ripgrep_*`) and puts its directory
on the PATH of its tool subprocesses (`sandbox_path_prefix`), so OpenCode's `glob` and `grep` tools and `rg` in the
shell work without network, as on the previous recipe. Pin OpenCode's plugin dependencies the same way
(`sandbox_plugin_dependencies_*`, see the `opencode_agent` README): without them each start waits for a plugin
install that cannot reach npm. Launch Gym with `+use_absolute_ip=true` when OpenSandbox needs a host-routable
model-server address.

```bash
gym env start \
  --config benchmarks/deepswe/opencode.yaml \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  --config responses_api_models/<model>/configs/<model>.yaml \
  ++deepswe_opencode_agent.responses_api_agents.opencode_agent.sandbox_executable_path=/mnt/opencode/opencode-linux-x64 \
  ++deepswe_opencode_agent.responses_api_agents.opencode_agent.sandbox_executable_sha256=<sha256>
```

A deployment without such a mount can have the resources server copy the binary into each agent sandbox instead,
with `agent_runtime_path` (see [Run other harnesses](#run-other-harnesses)); the agent then pins the copy:

```bash
  ++deepswe_opencode_resources_server.resources_servers.deepswe.agent_runtime_path=/path/to/opencode-linux-x64 \
  ++deepswe_opencode_agent.responses_api_agents.opencode_agent.sandbox_executable_path=/tmp/nemo-gym-deepswe/runtime \
  ++deepswe_opencode_agent.responses_api_agents.opencode_agent.sandbox_executable_sha256=<sha256>
```

## Run Hermes rollouts

`benchmarks/deepswe/hermes.yaml` runs `hermes_agent` on the same episode: the same agent sandbox, three-hour budget,
episode bound and verifier as the OpenCode recipe. The Agent Server stages Hermes's runtime into the sandbox, so
nothing has to be mounted and the sandbox needs no network. The recipe raises Hermes's step limit to 1000 model calls
(`max_turns`); its default of 90 ends runs on these tasks within minutes. To compare the two harnesses under the same
limit, give OpenCode `opencode_config.agent.build.steps: 1000`. Hermes keeps its own per-command timeout (180 seconds)
and toolsets, and declares the 262144-token context window; match that value to the serving window when you change it.

```bash
gym env start \
  --config benchmarks/deepswe/hermes.yaml \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  --config responses_api_models/<model>/configs/<model>.yaml
```

## Run NOOA rollouts

`benchmarks/deepswe/nooa.yaml` runs `nooa_agent` (NOOA's BenchAgent, in sandboxed mode) on the same episode: the same
agent sandbox, three-hour budget, episode bound and verifier as the OpenCode recipe. The agent sandbox has no network,
so NOOA installs its runtime from an offline bundle that you build once per checkout, outside the task sandbox, on a
host with Docker. The bundle is bound to the checkout's tracked source: build it again after any change. Build it on
`manylinux_2_28`, which has ready-made wheels for the current scipy and numpy and which the DeepSWE task images can
run; the default builder image (`manylinux2014`) builds them from source.

```bash
export NOOA_SWE_RUNTIME_WHEELHOUSE=/absolute/path/to/new-runtime-bundle
python -m responses_api_agents.nooa_agent.offline_runtime \
  --output "$NOOA_SWE_RUNTIME_WHEELHOUSE" --target x86_64/gnu \
  --builder-image quay.io/pypa/manylinux_2_28_x86_64:latest
gym env start \
  --config benchmarks/deepswe/nooa.yaml \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  --config responses_api_models/<model>/configs/<model>.yaml
```

NOOA has no model-call limit by default (`max_policy_calls`), and the recipe declares the 262144-token context window
(`context_window`); match that value to the serving window when you change it. A run that reaches the three-hour worker
ceiling is graded as it stands, as with OpenCode and Hermes.

## Run OpenClaw rollouts

`benchmarks/deepswe/openclaw.yaml` runs `openclaw_agent` on the same episode: the same agent sandbox, three-hour
budget, episode bound and verifier as the OpenCode recipe. The agent sandbox has no network, so the recipe sets
`sandbox_runtime_upload`: the Agent Server host downloads Node.js and the pinned OpenClaw release once per sandbox
platform and uploads them at each seed. The host needs HTTPS access to nodejs.org and to the npm registry until that
cache is warm; nothing has to be mounted or built beforehand.

```bash
gym env start \
  --config benchmarks/deepswe/openclaw.yaml \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  --config responses_api_models/vllm_model/configs/vllm_model.yaml \
  ++policy_model.responses_api_models.vllm_model.separate_reasoning_in_chat_replies=true \
  ++deepswe_openclaw_agent.responses_api_agents.openclaw_agent.model_compat.requiresReasoningContentOnAssistantMessages=true
```

The last two lines let a reasoning model see its earlier reasoning after a tool call. They are separate settings:

- `separate_reasoning_in_chat_replies` is for `vllm_model` with `uses_reasoning_parser: true`. OpenClaw removes
  `<think>` tags from an assistant reply before it returns the reply on later requests, and `vllm_model` sends the
  reasoning inline, as those tags, unless this is set. Leave it out for a model without a reasoning parser or for
  another model server.
- `model_compat.requiresReasoningContentOnAssistantMessages` is for any model server whose replies carry the
  reasoning in its own field (`reasoning_content`). At the adapter's default `thinking: off`, OpenClaw 2026.11.5
  discards that reasoning as it arrives unless this flag is set or it recognizes the model ID as one that needs
  the reasoning returned. Leave it out for a model that sends no reasoning.

The model's chat template must keep that reasoning too. For Super templates that default to dropping historical
thinking, also set `chat_template_kwargs.truncate_history_thinking: false` on the `vllm_model` server: such a
template drops the reasoning of every turn before the last user message, and OpenClaw adds user messages during a
task (after compaction, and when a turn ends without a result).

The recipe declares the 262144-token context window (`context_window`) and a 131072-token output limit per model call
(`max_output_tokens`); match the window to the serving window when you change it. It raises the limit of one model
call to 30 minutes (`model_timeout_seconds`). OpenClaw has no model-call limit.

The resources server keeps each episode session until the Environment Server closes it. A session that is never
closed expires after the agent sandbox's `ttl_s`, and shutdown stops what is left. Verify grades a session once: an
identical retry returns the same verdict, and a verify after close is masked as a lost session.

Agent settings live under `deepswe_opencode_agent.responses_api_agents.opencode_agent`. The previous
`opencode_sandboxed_agent` recipe's settings map to that block as follows:

| Previous setting | Now |
| --- | --- |
| `sandbox_timeout: 10800` | `timeout: 10800` |
| `opencode_max_context_window` | `context_window`; `max_output_tokens` follows it, as the previous output limit did |
| `remote_opencode_install_script_path`, `remote_opencode_binary_path` | `sandbox_executable_path` and `sandbox_executable_sha256` (no install script) |
| `remote_opencode_musl_binary_path` | `sandbox_executable_path` and `sandbox_executable_sha256` of the musl build, for musl images |
| `local_ripgrep_binary_path` | `sandbox_ripgrep_path` and `sandbox_ripgrep_sha256` |
| `opencode_config.permission` | Same command restrictions; `webfetch`, `websearch` and `skill` are disabled under `opencode_config.tools` |
| `execution_failure_reward_zero: false` (a run that ended on an OpenCode error was still verified and graded normally) | A run on which OpenCode reports a model error returns status `failed` and is still verified and graded. A run that fails without one (lost sandbox, nonzero exit, no assistant result) fails the episode instead of scoring 0 |
| OpenCode read the repository's `AGENTS.md` or `CLAUDE.md` and project config | `session_project_config: true` |
| `datasets` | Unchanged, on this agent block |

The session path does not support these previous controls, and the agent ignores them if they are set:

- `opencode_model_call_timeout` (one hour per model request): model requests have no per-request deadline; the
  three-hour budget bounds the run.
- `token_id_capture`, `debug` and `artifacts_dir`. The transcript is returned in the rollout's agent observations
  instead of an export file; set `export_dir` to also keep OpenCode's own exports in the sandbox.

Earlier reasoning reaches the model as before. Gym's vLLM model server returns it inside `<think>` tags in the
assistant content, OpenCode sends that content back in later requests, and the model server moves it into the
reasoning field before calling vLLM.

As in upstream DeepSWE v1.1, the agent must commit its work. At verification time the resources server executes the
task's pinned `[[verifier.collect]]` hook, which writes `git diff --binary <base_commit> HEAD` to
`/logs/artifacts/model.patch`. That patch is applied and graded in a fresh verifier sandbox. The untrusted agent
sandbox defaults to deny-all egress, and the OpenCode benchmark adds only the resolved Gym model-server host to that
policy. The trusted fresh verifier keeps the canonical container network stack because the current egress sidecar
disables IPv6 loopback required by upstream test suites; verifier assets and the submitted patch are supplied only
by the resources server.

## Run Claude Code rollouts

`benchmarks/deepswe/claude_code.yaml` runs `claude_code_agent` on the same episode: the same agent sandbox, three-hour
budget, episode bound and verifier as the OpenCode recipe. Claude Code calls the policy model through the model
server's Anthropic Messages route, so the run needs no Anthropic credential. The agent sandbox has no network: the
Agent Server host downloads the pinned Claude Code release once and uploads it at each seed. The host needs HTTPS
access to the Claude Code release host until that cache is warm; nothing has to be mounted or built beforehand.

```bash
gym env start \
  --config benchmarks/deepswe/claude_code.yaml \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  --config responses_api_models/vllm_model/configs/vllm_model.yaml
```

The recipe names the model with a `[1m]` suffix and sets `CLAUDE_CODE_AUTO_COMPACT_WINDOW` to 262144: Claude Code
assumes a 200,000-token window for a model name it does not know, and that variable can only lower the window.
Match it to the serving window when you change it. The recipe asks for at most 128,000 output tokens per model call
(`max_output_tokens`), raises Claude Code's turn limit (`max_turns`), and turns its web search and fetch tools off.

## Run Pi rollouts

`benchmarks/deepswe/pi.yaml` runs `pi_agent` on the same episode: the same agent sandbox, three-hour budget, episode
bound and verifier as the OpenCode recipe. The agent sandbox has no network, so Pi cannot install its runtime
(Node.js and the Pi package) there. Build the runtime archive once, on a Linux x86_64 glibc machine or container
with network access, and point the recipe at it; the Agent Server uploads it at each seed
(see `responses_api_agents/pi_agent/README.md`):

```bash
bash responses_api_agents/pi_agent/install_pi_runtime.sh /tmp/pi-runtime 1.5.2
tar -czf /absolute/path/to/pi-runtime.tar.gz -C /tmp/pi-runtime node pi
export PI_RUNTIME_ARCHIVE=/absolute/path/to/pi-runtime.tar.gz
gym env start \
  --config benchmarks/deepswe/pi.yaml \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  --config responses_api_models/vllm_model/configs/vllm_model.yaml
```

The recipe declares the 262144-token context window Pi compacts against (`context_window`). Match it to the serving
window when you change it.

## Run other harnesses

`deepswe/pi` gets its runtime as an archive that the Agent Server uploads (see
[Run Pi rollouts](#run-pi-rollouts)), not through `agent_runtime_path`; what this section says about a runtime
directory and `DEEPSWE_PI_RUNTIME` applies to `deepswe/codex`.

`benchmarks/deepswe/{pi,codex,deepagents}.yaml` are presets of the DeepSWE benchmark, as `openclaw.yaml` is (see
[Run OpenClaw rollouts](#run-openclaw-rollouts)): the same tasks, resources server and verifier, with another
harness in place of OpenCode. A preset is not a benchmark of its own and
has no manifest; the resources server's `allowed_agents` (`configs/deepswe.yaml`) lists every preset's harness. Each
preset binds its own resources server, agent and `single_agent_turn_legacy` Environment Server instances
(`deepswe_<harness>_*`), narrows that resources server's `allowed_agents` to its harness, and lets the agent sandbox
reach the policy model server's host (`sandbox_model_server`) and nothing else. Each harness keeps the three-hour agent
budget and the 18,000-second episode bound of the OpenCode benchmark. Every harness calls the model server from inside
the agent sandbox, so launch Gym with `++use_absolute_ip=true '++absolute_ip_server_types=[responses_api_models]'`:
the model servers take the host's reachable address, and every other server, the head server included, stays on
loopback. The presets leave both out because a top-level key applies to every server of the run, including other
benchmarks composed with them.

Select a harness with its preset (`--benchmark deepswe/<harness>`), not with `--agent-type` on the OpenCode benchmark.
These harnesses are session agents, which run only where a config binds them, and the preset also sets the harness's
runtime, budget and concurrency for DeepSWE.

To run `deepswe/opencode` in the same batch as another preset, add `++environment_routing_mode=agent`, or run the
presets separately. `deepswe/opencode` sets `environment_routing_mode: taskset`, which refuses the other presets'
rows: they carry no taskset and reach their Environment Server through their agent. With `agent`, the OpenCode rows
still follow their taskset route and the other rows follow their agents.

The agent sandbox cannot download a harness runtime, so each config gets one in without network:

| Config (`--benchmark`) | Runtime in the agent sandbox | What to provide |
| --- | --- | --- |
| `deepswe/opencode` | The OpenCode binary (`sandbox_executable_path`) | A mounted copy, or `agent_runtime_path` (above) |
| `deepswe/openclaw` | Node and OpenClaw, uploaded by the Agent Server host (`sandbox_runtime_upload`) | Nothing; the host needs HTTPS access until its cache is warm (above) |
| `deepswe/pi`, `deepswe/codex` | Node and the harness package (`sandbox_runtime_dir`) | `DEEPSWE_PI_RUNTIME`, `DEEPSWE_CODEX_RUNTIME` |
| `deepswe/langchain_deepagents` | A private Python with deepagents, installed by the Agent Server host (`SandboxPythonRuntime`) | Nothing; the host needs `uv` and access to the package index |

`agent_runtime_path` is a file or directory on the resources server's host. The resources server copies it into
every agent sandbox at `/tmp/nemo-gym-deepswe/runtime`, after ripgrep and before the agent session starts: a file as
an executable, a directory's contents into that directory. It packs a directory once at startup and sends it as one
gzip tar, which the sandbox's `tar` unpacks. A file named `*.tar.gz` or `*.tgz` is such a directory packed ahead
(`tar -czf codex-runtime.tar.gz --owner=0 --group=0 -C /path/to/codex-runtime .`) and is unpacked the same way; on a
shared filesystem that is slow with many small files, give the archive rather than the directory. A blank path (the Pi or Codex preset with its environment variable unset
or empty), a path that does not exist, a directory that holds the Gym checkout or the DeepSWE tasks, or a file or
directory inside the tasks stops the server at startup. The harness then checks what it finds there against its
pinned version and refuses the seed otherwise.

Build a Node runtime with the harness's own installer on an x86_64 Linux host with network, at the version the
benchmark pins and at the path it will have in the sandbox. Both runtimes have that path, so move each away once it is
built:

```bash
bash responses_api_agents/pi_agent/install_pi_runtime.sh /tmp/nemo-gym-deepswe/runtime 1.5.2
mv /tmp/nemo-gym-deepswe/runtime /path/to/pi-runtime
bash responses_api_agents/codex_agent/install_codex_runtime.sh /tmp/nemo-gym-deepswe/runtime 0.144.4
mv /tmp/nemo-gym-deepswe/runtime /path/to/codex-runtime
```

The task images are Debian with glibc, so a runtime built on a glibc host runs there. One way to get such a host is
a sandbox of a task image with network, from which the directory is downloaded. Each runtime is a few hundred
megabytes, and every agent sandbox receives its copy, at most two uploads at a time per resources server, while its
episode's deadline runs. So the Pi and Codex presets admit at most 128 episodes at once (`max_concurrent_episodes`),
and the others wait for admission before their deadline starts. At high concurrency, a runtime mounted read-only into
the sandboxes avoids that cost.

```bash
export DEEPSWE_PI_RUNTIME=/path/to/pi-runtime
gym eval run --benchmark deepswe/pi --split benchmark \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  --config responses_api_models/vllm_model/configs/vllm_model.yaml \
  -o results/deepswe-pi/rollouts.jsonl ++use_absolute_ip=true '++absolute_ip_server_types=[responses_api_models]' \
  ++policy_model.responses_api_models.vllm_model.propagate_context_overflow_errors=true
```

`propagate_context_overflow_errors=true` passes the model server's context-length error to Pi, which then compacts
its history and continues. By default `vllm_model` returns an empty, length-capped completion instead, and Pi ends the
run at the context limit. With `openai_model`, set `propagate_upstream_http_status_codes: [400]`.
