# harness_agent

A private Environment Server runs each harness trial. It uses a workspace granted by the task owner when the task supplies one, and otherwise creates and closes the workspace itself. A failed trial asks the owner to release a borrowed workspace by session ID.

> [!WARNING]
> **Deprecated.** `harness_agent` runs each episode through its own legacy `/run` path, behind a `legacy_agent`
> environment server, and will be removed after the environment-server migration. Do not build new benchmarks,
> agents or configs on it. Use the harness's own agent with sandbox sessions under an environment server instead
> (`claude_code_agent`, `codex_agent`, `hermes_agent`, `pi_agent`, `opencode_agent` and so on); the `job_bench` and
> `workspace_bench` configs do this through `single_agent_turn_legacy`. Sandbox handling stays shared on that path:
> the resources server starts, lends and stops the task sandbox (`SandboxSessionResourcesServer`), the environment
> server orders seed, turn, verify and close, and each agent launches and stops its CLI in the lent sandbox through
> the shared helpers in `nemo_gym/agents/utils/`. The `swe_atlas_qa` and `rna_design` configs still run on this agent
> until they move, and `harness_exa_search` still builds on its agent registry:
>
> - Every `swe_atlas_qa` harness has a session agent that works in a sandbox the resources server lends (`deepagents`
>   and `mini_swe` through `langchain_deepagents_agent` and `mini_swe_agent`, without the Fabric adapters), but the
>   `swe_atlas_qa` resources server does not lend its task sandbox yet.
> - `rna_design` forwards its MCP tools to Claude Code, and `claude_code_agent` does not accept required remote tools.
>
> Existing configs keep working; the agent logs a deprecation warning when it starts.

Runs any gym agent harness in a sandbox with any resources server.

## Per-task metadata keys

Task shape lives in the dataset rows to remain agnostic, not the agent config. 
Reserved keys in `responses_create_params.metadata`:

| Key | Behavior when present |
|---|---|
| `docker_image` | sandbox image for the task (else the `sandbox_image` default) |
| `workdir` | in-box dir the agent's `repo_dir` points at, so edits land in the graded tree, unless `agent_kwargs` sets that key |
| `sandbox_eval` | JSON grading spec run in the box right after the solve, reward goes in response metadata as `sandbox_reward` (the spec is stripped from the agent's request so it cannot peek at tests) |


Tasks with an external verifier (e.g. math) need none of these beyond an image.

## Model endpoint

The harness inside the sandbox calls the Gym model server named by `model_server` (its `host:port`), so the
server's request handling, model-call capture and training token capture apply to every in-box call.

Set `sandbox_model_base_url` only when the sandbox cannot reach that `host:port`, for example sandboxes on a
cluster without a route to compute nodes. Point it at a relay, tunnel or gateway that forwards to the same
model server. A URL that bypasses the model server (such as a backend vLLM or API URL) skips its handling and
capture.
