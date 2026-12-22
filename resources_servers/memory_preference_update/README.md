# Memory policy training environments

Five Gym environments share a bounded memory ledger and a deterministic verifier.
Each episode presents a sequence of fictional events through `next_event`.
The agent can read, write, and delete ledger entries, then return a structured
decision. A passing episode consumes every event and matches the exact final
decision, final ledger, and any specified intermediate ledger snapshots. A
snapshot records the ledger immediately before the next event becomes visible.

- `memory_preference_update` checks scoped and future-effective corrections.
- `memory_scope` checks authority across similar team and project names.
- `memory_retention` checks what the agent retains under a two-record limit.
- `memory_deletion` checks revocation followed by a stale import.
- `memory_conflict` checks whether evidence warrants action or clarification.

These are pilot training tasks. Each family has four training rows, two validation
rows and two quickstart examples drawn from training. Within each split the
paired cases vary the controlling condition. Validation uses separate fictional
entities with the same task mechanics. Handoffs are observable events and ledger
checkpoints. The standard Gym harness retains conversational context during an
episode, so scores do not isolate recall after context reset. The reference
verifier and runtime are local and require no memory service.

From the repository root, with a Gym virtual environment:

```bash
gym env validate --sync memory_preference_update
gym env test memory_preference_update
gym env publish memory_preference_update
gym eval run --environment memory_preference_update --split validation \
  --model-type openai_model --output results/memory_preference_update.jsonl
```

The evaluation command requires a tool-capable model configured for Gym. The
first three commands are local checks. Replace the environment name to run any
of the five task families.

The code and authored fictional examples are licensed Apache-2.0.
