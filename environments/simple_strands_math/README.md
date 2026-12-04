# Simple Strands Math

Simple Strands Agent with math tasks using [benchmark-harnesses](https://github.com/strands-labs/benchmark-harnesses).

The historical recipe uses the whole-episode relay. Its tool sandbox isolates tool operations while the Strands agent loop runs in the Agent Server process. The relay cannot supply a separate grading sandbox and The Math-Verify Resources Server rejects this recipe at startup. This pairing needs a sandboxed agent loop and native session routing before it can produce a score.

The commands below identify the historical invocation.

```bash
gym env start --environment simple_strands_math --model-type openai_model

gym eval run --no-serve \
  --agent simple_strands_math_agent \
  --input environments/simple_strands_math/data/example.jsonl \
  --output environments/simple_strands_math/data/example_rollouts.jsonl \
  --limit 5
```

```bash
python environments/simple_strands_math/prepare.py --split train
```
