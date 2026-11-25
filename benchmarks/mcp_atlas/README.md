# MCP-Atlas benchmark

`config.yaml` runs MCP-Atlas with `simple_agent`; the resources server's README
(`resources_servers/mcp_atlas/README.md`) describes the tasks, backends, judge and setup. This file covers the other
harnesses.

## Session harnesses

`opencode.yaml`, `openclaw.yaml`, `hermes.yaml`, `pi.yaml`, `codex.yaml` and `nooa.yaml` run that harness in place of
`simple_agent`, with `config.yaml`'s resources server, backend, judge and tasks. For example, with OpenCode:

```bash
gym eval prepare --benchmark mcp_atlas/opencode
gym eval run \
    --model-type vllm_model \
    --benchmark mcp_atlas/opencode \
    --agent-type opencode_agent \
    --split benchmark \
    --output results/mcp_atlas_opencode.jsonl \
    --model-url <vllm_base_url> \
    --model-api-key <vllm_api_key> \
    --model <served_model_name> \
    '++policy_model.responses_api_models.vllm_model.sampling_overrides={temperature: 1.0, top_p: 0.95}' \
    ++policy_model.responses_api_models.vllm_model.propagate_context_overflow_errors=true
```

| Preset | `--agent-type` | Tools reach the model as | Output per call / context | Stops at |
| --- | --- | --- | --- | --- |
| `opencode` | `opencode_agent` | `mcp_atlas_<tool>` (MCP) | 32,768 / 229,376 | `timeout` 2,400 s |
| `openclaw` | `openclaw_agent` | `mcp_atlas__<tool>` (MCP) | 32,768 / 262,144 | `timeout` 2,400 s |
| `hermes` | `hermes_agent` | `mcp_mcp_atlas_<tool>` (MCP) | 32,768 / 262,144 | `max_turns` 256, 2,400 s |
| `pi` | `pi_agent` | `atlas_<tool>` (MCP) | 32,768 / 229,376 | `timeout` 2,400 s |
| `codex` | `codex_agent` | the `mcp__mcp_atlas` namespace (MCP) | none / 262,144, compacts at 196,608 | `timeout` 2,400 s |
| `nooa` | `nooa_agent/nooa_sandboxed` | the rows' names (direct HTTP) | NOOA's / 262,144 | 256 model calls; 33 of 500 tasks only (see NOOA) |

- **Tools.** The presets set `expose_tools_over_mcp` on the resources server, which then serves every tool of its
  `tool_catalog_path` (the bundled `tool_catalog.json` by default) over MCP through the same route as direct HTTP,
  and grants each rollout only its row's `verifier_metadata.enabled_tools`. The five sandboxed harnesses take their
  tools from that grant (`resources_tool_transports: [mcp]`) and refuse a tool list in the request, so they run on
  `prepare_harness_neutral.py`'s rows: `prepare.py`'s rows without `responses_create_params.tools`. Nothing in the
  presets changes the rows of other benchmarks in the same run. NOOA has no MCP client: it keeps `config.yaml`'s rows
  and calls the tools over direct HTTP, as `simple_agent` does.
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
  sandboxed harness stops on its own at 2,400 s and is scored on its last message. A harness waits 1,900 s for one
  MCP tool call, longer than the resources server's `tool_call_timeout_s` (1,860 s): the server serializes a rollout's
  calls, so a call the harness abandoned would hold the next one anyway, and the model reads the server's own
  timeout message instead. Hermes stops at 256 turns and NOOA at 256 model calls, `simple_agent`'s `max_steps`; the
  resources server ends every harness's tool use at 100 calls.
- **Concurrency.** An environment server starts at most `sandbox_max_concurrency` episodes at once (32), the task
  sandboxes its resources server runs; later episodes wait in the queue (`queue_timeout_seconds` 86,400) before their
  deadline starts, and each harness runs that many sessions. Presets selected together share `mcp_atlas`'s
  sandboxes, so lower `max_concurrent_episodes` on each when a run selects several.
- **Pi.** Pi names each tool `<resources server>_<tool>` and refuses a name over 64 characters, which two catalog tools
  exceed under `mcp_atlas` (`clinicaltrialsgov-mcp-server_clinicaltrials_analyze_trends`); 59 of the 500 tasks offer
  one. `pi.yaml` therefore runs a copy of `config.yaml`'s resources server named `atlas` (`_copy`, with the same
  settings and its own sandboxes). The original `mcp_atlas` stays in the run for other presets and benchmarks, and
  starts idle in a Pi-only run.
- **Sandbox.** Each sandboxed harness runs in a sandbox it creates through the `sandbox` provider, as set up by the
  agent's `configs/profiles/benchmark.yaml` (OpenSandbox), with `python:3.12`: the task needs no files there. The
  presets set `sandbox_provider: sandbox` on their own agent too, because the config `--agent-type` loads after the
  preset resets it for Hermes, which would otherwise run on the agent server's host. OpenCode, OpenClaw, Pi and Codex
  download their runtime at the start of each episode, so their sandboxes keep the provider's network
  (`network_access: inherit`), and the model can reach the live web from the harness's shell; OpenCode's own
  `webfetch` and `websearch` are refused by the agent's benchmark permissions. Hermes's runtime comes from the agent
  server, so `hermes.yaml` uses `model_and_tools`.
- **Reachable routes.** The harness calls the resources server's `/mcp` from its sandbox, so the presets set
  `absolute_ip_server_types: [responses_api_models, resources_servers]`. That makes every route of the resources
  server reachable from the sandbox, `/close` and `/verify` included, as for the other benchmarks whose tools a
  sandboxed harness takes over MCP (hle, hle_diamond, agentic_mme, browsecomp). Serving `/mcp` on its own listener
  would fix it for all of them.
- **NOOA** runs embedded (`execution_mode: embedded`): the resources server lends no sandbox, which NOOA's sandboxed
  mode needs, so its `execute_python` runs on the agent server's host. NOOA binds each tool as a Python method and
  refuses a name that is not a Python identifier. 138 of the catalog's 320 tools, from 19 of its 36 servers, have a
  `-` in their name (every tool of `desktop-commander`, `notion`, `mongodb`, `google-maps` and others). 467 of the
  500 tasks offer at least one; those fail at the agent and are left out of the score, so `nooa.yaml` covers 33 tasks
  until NOOA accepts other tool names. Select NOOA with `--agent-type nooa_agent/nooa_sandboxed`, or leave
  `--agent-type` off: `--agent-type nooa_agent` is refused, because its config adds an environment server with no
  resources server after the preset is loaded. `nooa_sandboxed` adds an unbound NOOA instance (`agent`) with a
  generated relay; no row routes to it.
- **One taskset.** The presets reuse `config.yaml`'s manifest and replace its `simple_agent`, so a run selects
  `mcp_atlas` or its presets, not both.
- These are not `simple_agent`-comparable runs: the harness's own loop, prompt and built-in tools (a shell, file tools,
  OpenCode's subagents) replace `simple_agent`'s, and those built-in tools act only inside the harness's sandbox.
