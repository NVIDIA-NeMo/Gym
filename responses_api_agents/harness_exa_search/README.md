# Harness Exa Search Environment

Runs a Gym agent harness in a sandbox with Exa search, then delegates grading
to the configured resources server. Benchmark-local configs are available for
Claude Code, Codex, OpenCode, Pi, Hermes, OpenClaw, Kilocode, Cline, Prime
Agent, Simple Strands, and NeMo Fabric DeepAgents. Validation depth varies by
harness, so use a one-task smoke test before a full run.

## Configuration

The Environment Server starts a fresh sandbox, lends it to the search harness and returns it to the provider at episode cleanup. It sends the response to the benchmark's verifier. Set the image, network rule, resources and lifetime on the Environment Server. Publish port 18080 when the harness uses the model relay.

The [Claude Code example](configs/harness_exa_search_claude_code.yaml) pairs the harness with an Environment Server. Set its `resources_server.name` to the benchmark's verifier.

| Agent option | Description |
| --- | --- |
| `model_server` | Gym model server. |
| `agent`, `agent_kwargs` | Harness from Gym's registry and arguments forwarded to its config. |
| `python` | Python executable for the runner. Defaults to `python3`. |
| `runtime_archive`, `setup_command` | Optional portable runtime or setup command executed inside the borrowed sandbox. |
| `sandbox_model_base_url` | Optional model URL reachable from the sandbox. Otherwise endpoint-capable providers relay requests through the Gym model server. |
| `exa_api_key` | Credential passed to the runner for Exa MCP. |
| `runner_timeout_seconds` | Optional timeout for the harness command. The Environment Server's `sandbox_config.ttl_s` bounds the sandbox lifetime on supported providers. |

For Claude Code, `agent_kwargs` are fields from `ClaudeCodeAgentConfig`.
`model` selects the hosted model, `max_turns` and `timeout` bound execution,
`bare` disables ambient local configuration, `system_prompt` requires web
research, and `claude_code_version` optionally pins the CLI version.

For remote sandboxes that cannot route to a cluster-private model address, the
agent opens a sandbox-local relay and forwards model traffic through the
configured Gym model server. This supports Messages, Responses, and Chat
Completions without an external tunnel.

See the complete, benchmark-specific config copies under
[`benchmarks/deepsearchqa/configs`](../../benchmarks/deepsearchqa/configs) and
[`benchmarks/widesearch/configs`](../../benchmarks/widesearch/configs). The
selected agent’s dependencies must be installed by its image or `setup_command`.
The Claude Code recipe above installs Gym and the Claude CLI inside a fresh
sandbox; it does not need a runtime archive from a cluster. `runtime_archive`
is an optional optimization for users who already have a compatible build.

## Benchmarks

- [`DeepSearchQA`](../../benchmarks/deepsearchqa/README.md) uses its
  single/set-answer resources server.
- [`WideSearch`](../../benchmarks/widesearch/README.md) uses its table-aware
  resources server.
