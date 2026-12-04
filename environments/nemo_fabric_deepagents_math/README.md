# NeMo Fabric DeepAgents Math

This historical recipe runs five examples through NeMo Fabric's whole-episode `/run`. The relay cannot provide a verifier sandbox. The Math-Verify Resources Server rejects this recipe at startup. A native DeepAgents session with isolated agent execution and a separate verifier is required to reproduce this harness under the sandbox contract.

The commands below identify the historical invocation.

```bash
gym env start --environment nemo_fabric_deepagents_math --model-type openai_model

gym eval run --no-serve \
  --agent nemo_fabric_deepagents_math_agent \
  --input environments/nemo_fabric_deepagents_math/data/example.jsonl \
  --output environments/nemo_fabric_deepagents_math/data/example_rollouts.jsonl \
  --limit 5
```
