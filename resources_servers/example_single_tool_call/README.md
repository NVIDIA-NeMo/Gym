# Description

This is an example environment with simple tool calls. The example data can be found in `example_single_tool_call/data/example.jsonl`.

## Configs

- `configs/example_single_tool_call_taskset.yaml` runs the example with `simple_agent` through the `single_agent_turn` Environment Server using a `taskset` and `environment_server_routes` (the recommended pattern for new JSONL pairings).
- `configs/example_single_tool_call.yaml` and `configs/example_single_tool_call_single_agent_turn.yaml` run the flat-row dataset through `single_agent_turn_legacy`, retained for flat-row compatibility and `configs/example_single_tool_call_tool_sidecar.yaml` inheritance.
- `configs/example_single_tool_call_tool_sidecar.yaml` runs `get_weather` in a sidecar of each attempt's sandbox group on OpenSandbox, with Simple Agent's loop in the group's main container. The Resources Server starts its own class there as the tool host, and no tool call reaches the Resources Server process. See "Tools in a sidecar" in the single-agent-turn Environment Server's README.

## Tutorial

For a hands-on walkthrough of building a single-step environment from scratch, see the [Single-Step Environment](https://docs.nvidia.com/nemo/gym/main/environment-tutorials/single-step-environment) tutorial.

# Licensing information
Code: Apache 2.0
Data: Apache 2.0

Dependencies
- nemo_gym: Apache 2.0
