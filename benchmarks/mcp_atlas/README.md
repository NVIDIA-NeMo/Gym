# MCP-Atlas benchmark

`config.yaml` runs MCP-Atlas with `simple_agent`; the resources server's README
(`resources_servers/mcp_atlas/README.md`) describes the tasks, backends, judge and setup. This file covers the other
harnesses.

## Session harnesses

`opencode.yaml`, `openclaw.yaml`, `hermes.yaml`, `pi.yaml` and `codex.yaml` run that harness in place of
`simple_agent`, with `config.yaml`'s resources server, backend, judge and tasks. Each harness runs in a sandbox of its
own and takes the task's tools over MCP. For example, with OpenCode:

```bash
gym eval prepare --benchmark mcp_atlas/opencode
gym eval run --benchmark mcp_atlas/opencode --agent-type opencode_agent \
  --config /absolute/path/mcp-atlas-network.yaml \
  --model-type vllm_model --model-url http://POLICY_HOST:8000/v1 --model POLICY_MODEL \
  --output results/mcp_atlas/opencode.jsonl \
  ++mcp_atlas_sandbox_image=ghcr.io/scaleapi/mcp-atlas:1.2.7 \
  ++mcp_atlas_judge_api_key='${oc.env:MCP_ATLAS_JUDGE_API_KEY}' \
  '++policy_model.responses_api_models.vllm_model.sampling_overrides={temperature: 1.0, top_p: 0.95}' \
  ++policy_model.responses_api_models.vllm_model.propagate_context_overflow_errors=true
```

`--config` names the deployment's network overlay, which Gym does not ship: the operator writes and reviews it for
the OpenSandbox deployment, as "Prepare the runtime and accounts" in the
[MCP-Atlas tutorial](../../fern/versions/latest/pages/evaluation-tutorials/mcp-atlas.mdx) describes. It declares
`sandbox.opensandbox.networking.enforces_network_policy: true` and sets `mcp_atlas_sandbox_options.network_policy`
(explicit `defaultAction: deny`) for the task sandbox; the harness's own sandbox gets the agent's `model_and_tools`
policy. Set `MCP_ATLAS_JUDGE_API_KEY` through the runtime's secret configuration.

| Preset | `--agent-type` | Tools reach the model as | Output per call / context | Stops at |
| --- | --- | --- | --- | --- |
| `opencode` | `opencode_agent` | `atlas_<tool>` (MCP) | 32,768 / 229,376 | `timeout` 2,400 s |
| `openclaw` | `openclaw_agent` | `atlas__<tool>` (MCP) | 32,768 / 262,144 | `timeout` 2,400 s |
| `hermes` | `hermes_agent` | `mcp__atlas__<tool>`, `-` as `_` (MCP) | 32,768 / 262,144 | `max_turns` 256, 2,400 s |
| `pi` | `pi_agent` | `atlas_<tool>` (MCP) | 32,768 / 229,376 | `timeout` 2,400 s |
| `codex` | `codex_agent` | the `mcp__atlas` namespace (MCP) | none / 262,144, compacts at 196,608 | `timeout` 2,400 s |

- **Tools.** The presets set `expose_tools_over_mcp` on the resources server, which then serves every tool of the
  bundled `tool_catalog.json` over MCP through the same route as direct HTTP, and grants each rollout only its row's
  `verifier_metadata.enabled_tools`. The harnesses take their tools from that grant
  (`resources_tool_transports: [mcp]`) and refuse a tool list in the request, so they run on
  `prepare_harness_neutral.py`'s rows: `prepare.py`'s rows without `responses_create_params.tools`. Nothing in the
  presets changes the rows of other benchmarks in the same run.
- **Model server.** The rows carry no sampling or output budget, and the sandboxed harnesses refuse them in the
  request: set sampling on the model server, as above, and do not pass `--temperature`, `--top-p` or
  `--max-output-tokens`. `propagate_context_overflow_errors=true` returns a context-length error to the harness, which
  then compacts; Pi needs it, and it applies to every benchmark of the run.
- **Context.** The limits assume a 262,144-token model. OpenCode and Pi ask for their output limit on every call, so
  their context window is the served length minus that limit; OpenClaw lowers a call's output to what the prompt
  leaves; Hermes compresses at 85% of `context_length`; Codex sends no output limit and compacts at 196,608 tokens.
  For another model, change `context_window` (Codex `model_context_window`, Hermes `context_length`) together with
  the output limit.
- **Time.** Each episode has 7,200 s (`default_episode_timeout_seconds`) for the task sandbox's start (up to
  `sandbox_startup_timeout_s`, 600 s), the harness's sandbox and runtime, the harness's run and the judge. Each
  harness stops on its own at 2,400 s and is scored on its last message. OpenCode, OpenClaw, Pi and Codex wait 120 s
  for one MCP tool call, longer than the resources server's `tool_call_timeout_s` (60 s, the upstream harness's
  per-call deadline) and the 10 s its provider adds: the server serializes a rollout's calls, so a call the harness
  abandoned would hold the next one anyway, and the model reads the server's own timeout message instead. Hermes
  stops at 256 turns, `simple_agent`'s `max_steps`; the resources server ends every harness's tool use at 100 calls.
- **Concurrency.** An environment server starts at most `sandbox_max_concurrency` episodes at once (32), the task
  sandboxes its resources server runs; later episodes wait in the queue (`queue_timeout_seconds` 86,400) before their
  deadline starts, and each harness runs that many sessions. Presets selected together share `mcp_atlas`'s
  sandboxes, so lower `max_concurrent_episodes` on each when a run selects several.
- **Tool names.** Each preset sets the resources server's `mcp_server_name` to `atlas`, the name harnesses
  prefix its tools with. Pi refuses a tool name over 64 characters, which two catalog tools exceed under
  `mcp_atlas` (`clinicaltrialsgov-mcp-server_clinicaltrials_analyze_trends`, offered by 59 of the 500 tasks).
  Every preset sets the same name, so presets selected together agree on it.
- **Sandbox.** Each harness runs in a sandbox it creates through the `sandbox` provider, as set up by the
  agent's `configs/profiles/benchmark.yaml` (OpenSandbox); the task needs no files there. The presets set
  `sandbox_provider: sandbox` on their own agent too, because the config `--agent-type` loads after the preset resets
  it for Hermes, which would otherwise run on the agent server's host.
- **Egress.** Every preset sets `network_access: model_and_tools`: the harness's sandbox reaches only the model server
  and the resources server that grants its tools, so the model cannot reach the web from the harness's shell
  (OpenCode's own `webfetch` and `websearch` are also refused by the agent's benchmark permissions). The agent sends
  that policy with each sandbox it creates and refuses a provider other than OpenSandbox; the OpenSandbox deployment
  must enforce it (`networking.enforces_network_policy: true`). With no network to download from, each harness's
  runtime is in its image or uploaded by the agent server:

  | Preset | Runtime | `sandbox_config.image` |
  | --- | --- | --- |
  | `opencode` | OpenCode 1.17.11 at `/usr/local/bin/opencode`, digest checked | `OPENCODE_REFERENCE_SANDBOX_IMAGE`, default `gym-opencode-hle-reference:local`, built from `responses_api_agents/opencode_sandboxed_agent/hle_reference_image` |
  | `openclaw` | uploaded by the agent server (`sandbox_runtime_upload`) | `python:3.12` |
  | `hermes` | uploaded by the agent server | `python:3.12` |
  | `pi` | Pi 1.5.2 and Node under `/opt` | `PI_SANDBOX_IMAGE`, built from `responses_api_agents/pi_sandboxed_agent/offline_science_image` |
  | `codex` | Codex 0.144.4 and Node under `/opt/codex-runtime` | `CODEX_SANDBOX_IMAGE`, built with `responses_api_agents/codex_agent/install_codex_runtime.sh` (below) |

  The Codex image is any glibc or musl Linux image with `bash` and the runtime installed by `codex_agent`'s
  installer, run from the Gym checkout:

  ```dockerfile
  FROM python:3.12
  COPY responses_api_agents/codex_agent/install_codex_runtime.sh /tmp/install_codex_runtime.sh
  RUN bash /tmp/install_codex_runtime.sh /opt/codex-runtime 0.144.4 && rm /tmp/install_codex_runtime.sh
  ```

  Setup checks that `/opt/codex-runtime` reports `codex-cli 0.144.4` and refuses the seed otherwise.

- **Development runs.** A run on a deployment that does not enforce egress policies is not isolated, and its scores
  are not reportable. For such a development run, the harness can download its runtime over the provider's network
  instead of taking it from an image. The OpenSandbox provider denies a sandbox's egress unless something asks for
  more, so switch its default rule off too, for example for OpenCode:

  ```bash
  ++sandbox.opensandbox.create.network_rule=inherit \
  ++mcp_atlas_opencode_agent.responses_api_agents.opencode_agent.network_access=inherit \
  ++mcp_atlas_opencode_agent.responses_api_agents.opencode_agent.sandbox_executable_path=null \
  ++mcp_atlas_opencode_agent.responses_api_agents.opencode_agent.sandbox_executable_sha256=null \
  ++mcp_atlas_opencode_agent.responses_api_agents.opencode_agent.sandbox_config.image=python:3.12
  ```

  For Pi and Codex, keep the provider override and set `network_access=inherit`, `sandbox_runtime_dir=null` and
  `sandbox_config.image=python:3.12` on `mcp_atlas_pi_agent.responses_api_agents.pi_agent` or
  `mcp_atlas_codex_agent.responses_api_agents.codex_agent`.
  OpenClaw and Hermes need no image of their own and run as shipped.
- **Reachable routes.** The harness calls the resources server's `/mcp` from its sandbox, so the presets set
  `absolute_ip_server_types: [responses_api_models, resources_servers]`, and `model_and_tools` allows the resources
  server's host on every port. That makes every route of the resources server reachable from the sandbox,
  `/seed_session`, `/verify` and `/close` included. The presets therefore set `mcp_bearer_token: true`: the server
  signs its sessions with a secret made for the run, not with the key anyone can derive from its class and name, so
  code the model runs in the harness's shell cannot forge its rollout's session cookie and verify it early, which
  would mask the rollout rather than score it. The harness gets its session token as a standard bearer token. The
  other benchmarks whose tools a sandboxed harness takes over MCP (gdpval, hle, hle_diamond, agentic_mme) still sign
  with the public key. The routes themselves still answer the sandbox:
  [#6746](https://github.com/NVIDIA-NeMo/Gym/pull/6746)'s `require_run_token`, once merged, makes the lifecycle
  routes answer only callers that hold the run's token, while `/mcp` stays open. Until then, inspect masked rollouts
  before reporting a score.
- **One taskset.** The presets reuse `config.yaml`'s manifest and replace its `simple_agent`, so a run selects
  `mcp_atlas` or its presets, not both.
- These are not `simple_agent`-comparable runs: the harness's own loop, prompt and built-in tools (a shell, file tools,
  OpenCode's subagents) replace `simple_agent`'s, and those built-in tools act only inside the harness's sandbox.
