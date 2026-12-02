# Description
This is a resources server for verifying the correctness of answers to mathematical problems.  It uses a combination of the Hugging Face Math-Verify library and an LLM as a judge.

The problems in the OpenMathReasoning dataset are taken from the
[OpenMathReasoning dataset](https://huggingface.co/datasets/nvidia/Nemotron-RL-math-OpenMathReasoning)
on Hugging Face.


# Example usage

## Running servers
The following are example commands for running this resources server, along with the simple agent and an OpenAI model:
```bash
gym env start \
    --model-type openai_model \
    --resources-server math_with_judge \
    --config nemo_gym/sandbox/providers/docker/configs/docker.yaml \
    +math_with_judge.resources_servers.math_with_judge.judge_model_server.name=policy_model
```

The tool-free Simple Agent and LangGraph math pairings call the model directly. Their Environment Server
uses `verifier_sandbox` to start a fresh, network-disabled group just before grading and release it afterward.
The Resources Server runs the Math-Verify check in that group. Select a provider named `sandbox` that can apply `no_network`, such as
`nemo_gym/sandbox/providers/docker/configs/docker.yaml` or an OpenSandbox one. Enroot cannot apply `no_network`, so it
is unsupported. A direct `/verify` call without a lent sandbox receives HTTP 422 before grading.

The OpenMathReasoning download below and `--download` under "Prepare for trajectory collection" fetch from the
GitLab model registry. They need the `mlflow` extra (`uv sync --extra mlflow`) and `mlflow_tracking_uri` and
`mlflow_tracking_token` in `env.yaml`.

To download the OpenMathReasoning dataset, the following command can be run:
```bash
gym dataset download --storage gitlab \
    --name math_open_math_reasoning \
    --revision 0.0.1 \
    --artifact open_math_reasoning_problems.jsonl \
    --output data/open_math_reasoning_problems.jsonl
```

Then, rollouts can be collected using a command such as the following:
```bash
gym eval run --no-serve \
    --agent math_with_judge_simple_agent \
    --input data/open_math_reasoning_problems.jsonl \
    --output results/example_open_math_reasoning_verify_responses.jsonl \
    --limit 5
```

## Prepare for trajectory collection
This writes `validation.jsonl` with each DAPO17k train problem repeated 16 times. NeMo RL reads only the
validation split when `is_trajectory_collection: true`. `--download` fetches `dapo17k` 0.0.1 from the GitLab
model registry.
```bash
gym dataset collate \
    --config resources_servers/math_with_judge/configs/dapo17k_trajectory_collection.yaml \
    --config responses_api_models/openai_model/configs/openai_model.yaml \
    --output-dir data/dapo17k_trajectory_collection \
    --mode train_preparation \
    --download
```

# Verifier limits

In the sandbox, each check runs in a forked child that is killed after `library_verifier_timeout_seconds`, which
bounds the time an answer can take, such as `9^9^9`. The child may also map at most `library_verifier_memory_limit_mb`
(default 4096) beyond what it inherits, so an answer that asks for a huge object, such as
`\operatorname{eye}(1000000000)`, fails in its child and scores 0; `null` removes the cap.

# Licensing information
Code: Apache 2.0<br>
Data:
- OpenMathReasoning: Creative Commons Attribution 4.0 International
- Math Stack Overflow: Creative Commons Attribution-ShareAlike 4.0 International

Dependencies
- nemo_gym: Apache 2.0
- math-verify: [Apache 2.0](https://github.com/huggingface/Math-Verify/blob/5d148cfaaf99214c2e4ffb4bc497ab042c592a7a/LICENCE)
