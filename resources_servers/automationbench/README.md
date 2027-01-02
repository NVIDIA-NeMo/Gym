# AutomationBench resources server

Serves [AutomationBench](https://github.com/zapier/AutomationBench) tasks as typed resources sessions, for any agent
that calls tools over direct HTTP or MCP. `benchmarks/automationbench/config.yaml` pairs it with `simple_agent` through
the `single_agent_turn` Environment Server, and the benchmark's session harness presets pair it with OpenCode, OpenClaw,
Hermes, Pi and Codex over MCP; see [the benchmark README](../../benchmarks/automationbench/README.md).

- **`/seed_session`** builds the task's simulated SaaS world (Gmail, Salesforce, Google Sheets, ...) from the row's
  `info.initial_state`, scoped to the services the task uses, as upstream's verifiers environment does.
- **`POST /api_search`, `/api_fetch`, `/base64_encode`** are upstream's `api` toolset, called on the session's world
  through Gym's `automationbench_env` (`api_fetch` takes `params` and `body` as JSON objects). The model gets each
  tool's text as it is, and an unknown tool, bad arguments or a failing call as error text, as under verifiers.
  With `expose_tools_over_mcp: true`, the server's `/mcp` endpoint lists the same three tools, with the names,
  descriptions and schemas the prepared rows send, and dispatches each call to the same handler, which returns the
  same text.
- **`/verify`** scores the final world with the benchmark's rubric. The reward is `aa_headline` by default: the share
  of objectives met, or 0 when any guardrail broke. The response also carries upstream's `partial_credit`,
  `task_completed_correctly`, the guardrail and objective counts, `task_name` and `domain`. A rubric that raises
  masks the sample as `verifier_error`.
- **`/close_session`** drops the world.

Configuration (`configs/automationbench.yaml`):

- `reward_fn`: `aa_headline` (default) or `partial_credit`. Both are reported either way.
- `export_assertion_results`: add every assertion's verdict to the verify response as `assertion_results`.
- `rows_carry_tools` (default `true`): set `false` only for rows without tools whose agent takes the tools from the
  MCP grant, as the benchmark's session harness presets do with `prepare_harness_neutral.py`'s rows. It needs
  `expose_tools_over_mcp: true`.
- `tool_sidecar`: serve the api toolset and each session's world from a sidecar of the attempt's sandbox group.
  The [OpenSandbox benchmark preset](../../benchmarks/automationbench/tool_sidecar.yaml) runs Simple Agent's loop in
  the group's main container. The sidecar runs this same class, seeded with the same task, and installs its runtime
  (Gym, verifiers, `automation-bench`, `datasets` at this server's versions) at the first prepare of each group. Before
  `/verify`, the world the agent's calls left is copied back here (`export_tool_state` there, `import_tool_state` here),
  and the rubric scores it as before; a world that cannot be copied fails the attempt as an infrastructure failure.
  The sidecar is seeded without the answer key: each assertion keeps only its type, which scopes the services the tools
  allow, so no tool route can return it. The `automation-bench` package installed there still ships the public tasks
  with their assertions, so code that reaches the sidecar's files through the provider's exec daemon (the limit the
  pairing config names) could read them: pair it only with an agent that runs no model-written code.

A row whose `responses_create_params` carries no tools was prepared before this server existed. `/seed_session` refuses
it with HTTP 422 before any model call, reading the params the typed seed carries beside `task_data`, and the message
says to re-run `gym eval prepare --benchmark automationbench`. A seed without those params, from a caller that does not
send them, is served, and `/verify` masks such a row's sample as `verifier_error` instead. Neither check applies with
`rows_carry_tools: false`: exposing the tools over MCP alone keeps both, since the seed does not say which transport
the episode's agent was granted. A task whose `info.initial_state` does not build a world is refused at seed with HTTP
422 as well.

Sessions are kept in the worker's memory and are not exported to partial-rollout checkpoints: an episode interrupted
by a crash starts over. The server runs with `num_workers > 1`: each session's requests are routed to the worker that
holds it, and the main process writes upstream's `api_search` schema index once, before any worker starts. Each search
re-reads the schema files and rebuilds its BM25 index, as under verifiers.

The tool dispatch comes from verifiers, as a transitional choice for exact tool parity with the `verifiers_agent`
recipe: `tool_env()` builds Gym's `AutomationBenchEnv` on a one-row placeholder dataset, and each call goes through
its `update_tool_args` and `tool_map`. That keeps verifiers' argument handling and `automationbench_env`'s `api_fetch`
overrides. verifiers stays a dependency without it: `automation-bench` itself requires `verifiers>=0.2.0`, and
`automationbench.runner`, which builds each session's world, imports verifiers and `datasets` when it loads. What the
dispatch adds is the git pin: `pyproject.toml` pins verifiers at the same revision as `verifiers_agent` and copies its
uv constraint, override and exclude lists. Calling upstream's tools directly, with those `api_fetch` overrides carried
here, would let the pin relax to upstream's range.

## Licensing information

Code: Apache 2.0
Data: MIT (AutomationBench)

Dependencies

- nemo_gym: Apache 2.0
- automation-bench: MIT
- verifiers: Apache 2.0
- datasets: Apache 2.0
