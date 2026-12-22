# Preference update resources server

The agent reads fictional events in order and maintains a bounded ledger with
`next_event`, `read_memory`, and `write_memory`. The verifier awards one point
when the agent reads every event and produces the correct final decision, final
ledger, and ledger checkpoint. Each checkpoint captures the ledger just before
the corresponding event is shown.

See the [environment README](../../environments/memory_preference_update/README.md)
for the task, data, and rollout command.
