# Optional Backboard experiments

Set `BACKBOARD_API_KEY` in the environment. Both scripts accept `--provider`
and `--model`. The default is `openai` / `gpt-4o`.

```bash
python examples/backboard_memory_training/generate.py \
  environments/memory_preference_update/data/train.jsonl \
  /tmp/memory-preference-augmented.jsonl --limit 1

python examples/backboard_memory_training/smoke.py
```

The first command asks for short scene-setting prefixes, preserves the original
event verbatim, and writes a new file. Review the generated prefixes for
unintended hints or meaning changes before using the output for training.
Only the synthetic event text goes to Backboard.

The second command runs a live Backboard tool loop against the same local
episode state and scorer used by Gym. It reports tool calls, completed events,
and reward. It does not exercise Gym's rollout orchestrator. Both scripts keep
Backboard's persistent memory disabled. The ledger lives locally.

Add `--reset-at-handoff` to the smoke command to start a fresh Backboard model
thread before the last event while retaining the local ledger. The smoke runner
can re-prompt a thread that finishes before processing all events. Its report
counts those continuations so the intervention is visible.
