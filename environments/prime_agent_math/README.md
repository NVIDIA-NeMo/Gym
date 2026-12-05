# Prime Agent Math

Runs math tasks with Prime Agent and verifies boxed answers with `math-verify`.

Set up the [agent sandbox image and Math-Verify grader](../../resources_servers/math_with_judge/configs/profiles/README.md) before starting the environment.

```bash
gym env start --environment prime_agent_math --model-type openai_model

gym eval run --no-serve \
  --agent prime_agent_math_agent \
  --input environments/prime_agent_math/data/example.jsonl \
  --output environments/prime_agent_math/data/example_rollouts.jsonl \
  --limit 5
```

```bash
python environments/prime_agent_math/prepare.py --split train
```
