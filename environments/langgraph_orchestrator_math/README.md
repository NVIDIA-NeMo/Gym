# LangGraph Orchestrator Math

Runs DAPO-Math-17k with the LangGraph orchestrator agent. Answers are graded by `math_with_judge` using `math-verify`. The LLM judge is disabled.

Set `policy_base_url`, `policy_api_key`, and `policy_model_name` in `env.yaml`.

## Prepare

```bash
python environments/langgraph_orchestrator_math/prepare.py
```

## Start

Math-Verify grades answers in a container with networking disabled. On the Environment Server host, the Docker CLI
must be able to reach a running daemon and run the `python:3.13-slim` image, either from the local cache or a registry.
See the [Math-Verify setup](../../resources_servers/math_with_judge/README.md) for the grader runtime requirements.

```bash
gym env start \
  --config environments/langgraph_orchestrator_math/config.yaml \
  --config nemo_gym/sandbox/providers/docker/configs/docker.yaml \
  --model-type openai_model
```

## Run

```bash
gym eval run --no-serve \
  --agent langgraph_orchestrator_math_agent \
  --input environments/langgraph_orchestrator_math/data/example.jsonl \
  --output results/langgraph_orchestrator_math_rollouts.jsonl
```
