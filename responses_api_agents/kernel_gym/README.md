# kernel_gym

`kernel_gym` runs a single model call or an agent harness in a GPU sandbox and scores the generated kernel with
[KernelBench](https://github.com/ScalingIntelligence/KernelBench). A kernel that is correct and faster than PyTorch
gets reward 1, else 0. Grading copies only the submitted `solution.py` into a fresh GPU sandbox with the original
reference and verifier. Infrastructure failures are retried once and then masked, not scored 0. Submitted code runs
in the verifier's Python process, so deliberate tampering with the grader is still possible.

## Prepare

```bash
python responses_api_agents/kernel_gym/prepare.py \
  --kernelbench ../KernelBench \
  --image registry.example/kernelbench:latest
```

The image must be pullable by the sandbox provider. Repeat `--problem-id` to select tasks.

## Run

Put the model and sandbox connection settings in the repository's gitignored `env.yaml`:

```yaml
policy_model_name: MODEL
policy_base_url: http://model-backend:8000/v1
policy_api_key: MODEL_API_KEY

sandbox:
  opensandbox:
    connection:
      domain: https://opensandbox.example
      api_key: OPENSANDBOX_API_KEY
```

```bash
gym env start \
  --config responses_api_agents/kernel_gym/configs/kernel_gym.yaml \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  --model-type openai_model

gym eval run --no-serve \
  --agent kernel_gym \
  --input responses_api_agents/kernel_gym/data/kernelbench.jsonl \
  --output results/kernel_gym_rollouts.jsonl
```

Each row has the trajectory, reward, compilation, correctness, runtime, speedup and mask.

If the sandbox cannot reach the Gym model server, set `sandbox_model_base_url` to the root URL of a relay that
forwards to that server, including its rollout and token-capture paths:

```yaml
kernel_gym:
  responses_api_agents:
    kernel_gym:
      sandbox_model_base_url: https://gym-model-gateway.example
```
