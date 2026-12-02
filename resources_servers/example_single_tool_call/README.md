# Description

This is an example environment with simple tool calls. The example data can be found in `example_single_tool_call/data/example.jsonl`.

## Configs

Both configs run the weather example through the single-agent-turn Environment Server. Each attempt lends a sandbox to Simple Agent, which calls the model and the Resources Server's `get_weather` tool from inside the sandbox. The Resources Server checks the answer.

- `configs/example_single_tool_call.yaml` selects `example_single_tool_call_simple_agent`.
- `configs/example_single_tool_call_single_agent_turn.yaml` selects `example_single_tool_call_session_agent`.

Compose the recipe and model config with a deployment config defining a `sandbox` provider that supports lending and enforces `model_and_tools`. For OpenSandbox, use the OpenSandbox provider config and enable `sandbox.opensandbox.networking.enforces_network_policy` only on a deployment with packet-level enforcement. The sandbox must be able to reach the advertised model and Resources Server addresses. The recipe enables host address discovery for those two server types.

## Tutorial

For a hands-on walkthrough of building a single-step environment from scratch, see the [Single-Step Environment](https://docs.nvidia.com/nemo/gym/main/environment-tutorials/single-step-environment) tutorial.

# Licensing information
Code: Apache 2.0
Data: Apache 2.0

Dependencies
- nemo_gym: Apache 2.0
