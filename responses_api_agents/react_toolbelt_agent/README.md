# ReAct Toolbelt agent server

Use this evaluation harness with the [APEX-Agents Pro presets](../../benchmarks/apex_agents_pro/README.md).
The Harbor environment server owns the task sandbox, workspace, app connections and verifier.
The agent server borrows the sandbox, installs the runner outside the workspace and launches
one supervised process per session. Identical retries join that activation. Closing the session
stops the process and disconnects from the sandbox.

## Session contract

- Seed with direct sandbox access and streamable HTTP MCP grants. Each grant carries its own
  headers. A required grant over `sse` or `stdio` is rejected at seed, and an optional one is
  left out. Same-origin redirects are allowed. A missing required server fails the run before
  inference. A missing optional server leaves an observation gap. MCP names must have unambiguous
  prefixes and tools cannot shadow the built-in Toolbelt functions. The runner accepts no
  task-supplied process environment, extra request tools or prompt override.
- Send a single text instruction to the episode's `/v1/responses` route. The runner uses the
  leaderboard prompt, Toolbelt, todo checks, ReSum and `final_answer`. Only tools discovered
  through the grants can enter the Toolbelt. Image results require a compatible model.
- The request can set `model`, `temperature`, `top_p` and a lower `max_output_tokens` limit.
  Configure reasoning effort in `orchestrator_extra_args` on the agent server. Request-level reasoning
  settings, tool choices other than `auto` and `parallel_tool_calls: false` return HTTP 422 before
  the runner starts. You can correct the request and retry in the same session.
- The sandbox must reach Gym's model server and the granted MCP URLs. Both the action loop and
  ReSum use the same rollout route. The model server holds the policy credential. The separate
  verifier holds the judge credential. The runner removes the grant file after reading it.
- The response includes the generated transcript, accepted final answer and usage summed over
  policy and summary calls. Missing usage leaves the total unknown. Session observations include
  the system prompt, response IDs, tool calls and compactions. Harbor writes the verifier's ATIF.
  ReSum rewrites model context, so use this preset for evaluation.

## Runtime

The agent server needs Git and uv. On a cold cache it fetches CPython 3.13.14, the pinned
[Archipelago runner and lock](https://github.com/Mercor-Intelligence/archipelago/tree/888cfeef61d2b2244e9db2abd33d4241aa155c85/agents)
(Apache-2.0) and hashed wheels including the aiohttp transport. It reads Mercor's
[Harbor adapter](https://huggingface.co/datasets/mercor/apex-agents-pro/tree/bf0de4575ba21dd0e51eeac45e23d194b9fc9012/agents/react_toolbelt_harbor)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) from the benchmark's pinned checkout
or Hugging Face. It verifies both source files and the extracted system prompt by SHA-256.
The archive contains the unmodified Archipelago source and license, `run_toolbelt.py` and
the prompt. Gym supplies session management, authenticated transports and transcript conversion.
Sandbox installation requires Linux, Bash, tar and gzip. It makes no GitHub or package-index requests.

To prebuild the Debian trixie x86_64 runtime, run from the repository root after setup.
Use `arch="aarch64"` for ARM64. For an offline driver, copy both printed files into
`sandbox_python/` under its Gym `cache_dir`. Use a trusted cache with the same architecture
and glibc target as the sandbox.

```bash
uv run --no-sync python - <<'PY'
import asyncio
from nemo_gym.sandbox import SandboxPlatform
from responses_api_agents.react_toolbelt_agent.runtime import prepare_runtime

platform = SandboxPlatform(arch="x86_64", libc="gnu", glibc_minor=41)
for archive in asyncio.run(prepare_runtime(platform)):
    print(archive)
PY
```

## Tests

The session and packaging tests run without downloading the harness. To include the HTTP
integration tests on a matching Linux host, unpack the two archives into the same empty directory
and point `REACT_TOOLBELT_TEST_PYTHON` to its `python/bin/python3`. These tests use the pinned
prompt and loopback MCP and model endpoints. They need no policy or judge key.

```bash
agent=responses_api_agents/react_toolbelt_agent
uv run --project "$agent" --frozen python -m pytest -q "$agent/tests"
```
