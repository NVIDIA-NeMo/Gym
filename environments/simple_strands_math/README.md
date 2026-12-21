# Simple Strands Math

Simple Strands Agent with math tasks using [benchmark-harnesses](https://github.com/strands-labs/benchmark-harnesses).

The recipe runs the agent through a `single_agent_turn_legacy` Environment Server. The Strands agent loop and its
model calls stay in the Agent Server process. Each `bash` command runs in a task sandbox the Environment Server lends,
from `python:3.13-slim` with no network. After the agent closes, Math-Verify grades the boxed answer in a separate
network-disabled sandbox. Select a provider named `sandbox` that enforces `no_network`, such as Docker.

```bash
gym env start --environment simple_strands_math --model-type openai_model \
  --config nemo_gym/sandbox/providers/docker/configs/docker.yaml

gym eval run --no-serve \
  --agent simple_strands_math_agent \
  --input environments/simple_strands_math/data/example.jsonl \
  --output environments/simple_strands_math/data/example_rollouts.jsonl \
  --limit 5
```

```bash
python environments/simple_strands_math/prepare.py --split train
```
