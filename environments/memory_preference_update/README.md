# Memory preference update

An account owner corrects a preference for one project starting on a future
date. Paired tasks ask what applies just before and just after that date. The
agent must record the correction before handoff while preserving the prior
preference and the account default. A correct final answer without the ledger
update earns zero reward.

The pilot includes four training tasks, two validation tasks with different
fictional entities, and two quickstart examples drawn from training. The Gym
harness retains the conversation within an episode, including across the
simulated handoff. Code and authored examples are licensed Apache-2.0.

Run one validation task with a configured, tool-capable model:

```bash
gym eval run --environment memory_preference_update --split validation \
  --model-type openai_model --limit 1 --output results/memory_preference_update.jsonl
```
