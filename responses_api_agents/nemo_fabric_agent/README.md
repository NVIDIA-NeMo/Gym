# NeMo Fabric Agent

Run interchangeable agent harnesses through [NeMo Fabric](https://github.com/NVIDIA/NeMo-Fabric) inside NeMo Gym.

`configs/` has a preset per Python adapter: Claude, Codex, Deep Agents, Hermes, mini-SWE-agent, and OpenHands. The
OpenClaw adapter is installed but has no preset, because it also needs the OpenClaw CLI and Node.js, which this server
does not provision (`npm install --global openclaw@2026.9.34`, Node.js 24.22.1 or later).

## Skip verification

Set the inherited agent options to run without calling the resources server's verifier:

```yaml
skip_verification: true
skip_verification_reward: 0.0
```

`/run` still seeds the resources session and returns the agent response, usage, turn count and Fabric result.
The result has `verification_skipped: true` and the configured reward; that reward is a placeholder, not a verifier score.
Verification remains enabled by default.

## Relay

Set `relay: true` to record each run with [NeMo Relay](https://github.com/NVIDIA/NeMo-Relay). The response is then
built from Relay's ATIF trajectory, unless the adapter's own output has more tool outputs or reasoning (Relay's ATIF
records no reasoning), and `fabric_result.relay_atif` holds the trajectories, since the Relay files are removed
after the run. Adapters without Relay support, and Hermes without a Hermes Agent build that supports Relay, run
without it. Relay is experimental: in NeMo Fabric 0.6.1 several adapters record tool calls without their outputs,
and mini-SWE-agent runs fail more often with it. Claude and Codex record through a Relay gateway that accepts a
plain-HTTP model URL only on loopback, so give them an HTTPS or loopback model URL.

Tool calls with Relay start and end timestamps also appear in `ng_agent_observations`
in a bundle with source `nemo_fabric`, as lifecycle timings with `timing_source: nemo_relay`.
Each measurement must match a tool call in the same trajectory step; subagent trajectories
retain separate invocation identities.
Paired Relay function IDs identify separate executions even when a tool-call ID repeats.
Conflicting evidence for one execution, copied context, and unmatched or invalid intervals are omitted.
Repeated identical measurements are emitted once. Timings from the same Relay session ID share
a stable wall-clock domain; absent session IDs leave that domain unknown.
Runs without usable measurements omit `ng_agent_observations`; the full trajectories remain in `fabric_result.relay_atif`.
The `/run` output uses only the current Fabric result, replacing observations echoed by
verifiers. Non-list `tool_invocations` metadata supplies no timing evidence.
