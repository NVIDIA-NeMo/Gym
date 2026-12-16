# NeMo Fabric Agent

Run interchangeable agent harnesses through [NeMo Fabric](https://github.com/NVIDIA/NeMo-Fabric) inside NeMo Gym.

## Setup

Install `requirements.txt` in the Gym controller environment. `runtime-requirements.txt` pins the shared runtime for
the mini-SWE and DeepAgents presets.

**Hermes** needs its own environment, because its runtime pins `openai==2.24.0` and Gym pins `openai==2.44.0`:

```bash
python3.13 -m venv .hermes-venv
.hermes-venv/bin/python -m pip install -r hermes-runtime-requirements.txt
```

```yaml
fabric_config:
  environment:
    env:
      ADAPTER_PYTHON: /absolute/path/to/.hermes-venv/bin/python
```

**mini-SWE** needs MCP 2 in a side directory that only the harness child sees. The portable dependency helper
builds it. For a local venv:

```bash
python -m pip install --no-deps --upgrade --target "$VIRTUAL_ENV/mini-mcp-site" 'mcp==2.3.0' 'mcp-types==2.3.0'
```

Do not install MCP 2 into the Gym controller, which stays on `mcp==1.29.0`. Ship the whole `mini-mcp-site` directory,
the `nemo-gym.mini-swe-agent` descriptor and Fabric's `share/nemo-fabric/adapters` data in any runtime bundle.

**DeepAgents** inside a task container: to allow absolute task paths, add
[the Gym DeepAgents descriptor](deepagents.fabric-adapter.json) to `fabric_config.discovery.local_paths`, select
`adapter_id: nemo-gym.deepagents` and set `harness_settings.filesystem_root: /`. Keep the default root on the host.

## Behavior

- mini-SWE ignores unknown model prices (`cost_tracking: ignore_errors`) and reports the cost as `null`. Set
  `fabric_config.models.default.settings.cost_tracking: default` to fail on them instead.
- On failure the agent saves the Fabric result and partial trace to `/logs/agent/fabric-result.json`. A mini-SWE turn
  limit returns an `incomplete` response with `stop_reason: turn_limit` so the answer file is still graded. Other
  failures raise.
