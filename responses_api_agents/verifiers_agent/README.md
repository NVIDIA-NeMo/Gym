# Description

This agent enables running Prime Intellect [verifiers](https://github.com/PrimeIntellect-ai/verifiers) environments, including many in Prime Intellect's [Environments Hub](https://app.primeintellect.ai/dashboard/environments?ex_sort=by_sections) in NeMo Gym. 

## Install Gym

```
git clone https://github.com/NVIDIA-NeMo/Gym
cd Gym
uv venv; source .venv/bin/activate; uv sync
```

## Test acereason-math example 

First set `env.yaml`, for example for a vLLM served model:
```
policy_base_url: "http://localhost:8000/v1"
policy_api_key: EMPTY
policy_model_name: "Qwen/Qwen3-4B-Instruct-2507"
```

```
# start nemo gym servers
gym env start \
    --config responses_api_agents/verifiers_agent/configs/verifiers_agent.yaml \
    --model-type vllm_model

# generate a rollout
gym eval run --no-serve \
    --agent verifiers_agent \
    --input responses_api_agents/verifiers_agent/data/acereason-math-example.jsonl \
    --output responses_api_agents/verifiers_agent/data/acereason-math-example-rollouts.jsonl \
    --limit 1

# view the rollout
tail -n 1 responses_api_agents/verifiers_agent/data/acereason-math-example-rollouts.jsonl | jq | less
```


## Testing new prime environments from environments hub

Some examples: `primeintellect/acereason-math`, `primeintellect/ascii-tree` and `primeintellect/alphabet-sort`.

### Install an environment
```
# deactivate the main nemo gym virtual environment
deactivate

# create a separate venv for installing prime environments
# (avoids dependency conflicts with the Gym or server venvs)
# for example, use ~/prime_venv
mkdir -p /path/to/prime_venv && cd /path/to/prime_venv
uv venv && source .venv/bin/activate

# install prime CLI and the environment
uv pip install tool prime
prime env install primeintellect/ascii-tree
```

### Create dataset
```
# navigate to the verifiers_agent directory (with the prime venv still active)
cd <gym-root>/responses_api_agents/verifiers_agent
python3 scripts/create_dataset.py --env-id primeintellect/ascii-tree --size 5 --output data/ascii-tree-example.jsonl
```

### Update agent server requirements
```
-e nemo-gym[dev] @ ../../
verifiers @ git+https://github.com/PrimeIntellect-ai/verifiers.git@main
--extra-index-url https://hub.primeintellect.ai/primeintellect/simple/
ascii-tree
```
### Update agent config
Create `configs/ascii-tree.yaml`, primarily updating env id, and any other env specific args: 
```
verifiers_agent:
  responses_api_agents:
    verifiers_agent:
      entrypoint: app.py
      model_server:
        type: responses_api_models
        name: policy_model
      model_name: ""
      vf_env_id: ascii-tree
      vf_env_args: {}
      group_size: 1
      max_concurrent_generation: -1
      max_concurrent_scoring: -1
      max_tokens: 8192
      temperature: 1.0
      top_p: 1.0

```

A row's own `vf_env_id` is used before the config's. To run rows that name one verifiers environment on another,
set `vf_env_id_map`, for example `vf_env_id_map: {env_a: env_b}`. The agent then loads `env_b` with this config's
`vf_env_args` for those rows, and you do not edit the data. The map is one lookup, not chained, so a target cannot
also be a key that maps elsewhere. A rollout record names the environment that ran (`response.env_id`), not the ID
in the row. To split results by the row's ID, join the rollouts with the input rows (the run's
`*_materialized_inputs.jsonl`) on `_ng_task_index`. The agent logs each mapping once, the first time a row uses it.

```
# return to Gym/ root and activate Gym/ virtual environment
cd ../../
deactivate
source .venv/bin/activate

# start nemo gym servers
gym env start \
    --config responses_api_agents/verifiers_agent/configs/ascii-tree.yaml \
    --model-type vllm_model

# generate a rollout
gym eval run --no-serve \
    --agent verifiers_agent \
    --input responses_api_agents/verifiers_agent/data/ascii-tree-example.jsonl \
    --output responses_api_agents/verifiers_agent/data/ascii-tree-example-rollouts.jsonl \
    --limit 1
```

## Integration notes

The patch to include prompt and generation token ids for preventing retokenization error when training with NeMo RL has been upstreamed into verifiers' `NeMoRLChatCompletionsClient`. We currently track verifiers `main` (`git+https://github.com/PrimeIntellect-ai/verifiers.git@main`) for this support; once verifiers `0.1.13` is released, the requirements pin will move to that tagged version.

For installing new prime environments and generating datasets, use a separate venv (outside of Gym) to avoid dependency conflicts with the `exclude-dependencies` section of Gym `pyproject.toml` and the server's pinned verifiers version. After generating your dataset, deactivate the separate venv and return to the Gym venv for running servers. Make sure to restart NeMo Gym servers with `gym env start` after any environment changes to ensure the pinned version of verifiers is used.

With observability on, each rollout's trajectory has a tool call record per call the model made. verifiers runs
the tool loop, so the agent times each call where a verifiers tool environment runs it (`call_tool`), in this
process: `timing_source: executor`, with `failed` when the tool raised. A call verifiers never ran, such as one with
arguments that do not parse, has no timing and a `tool_timing_unavailable` gap.

# Licensing information
Code: Apache 2.0
Data: N/A

Dependencies
- nemo_gym: Apache 2.0
- verifiers: Apache 2.0
