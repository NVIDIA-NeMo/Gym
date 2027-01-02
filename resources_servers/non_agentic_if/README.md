# Non-Agentic IF resources server

Use the [benchmark runbook](../../benchmarks/non_agentic_if/README.md) for
private data preparation, evaluation, recovery and real rollout results.

Gym's `single_agent_turn_legacy` sends each answer to `POST /verify`.
The verifier checks the task, frozen request, output cap and captured stream
before grading the visible delivery. The first eligible complete answer fixes
the selection. A bounded or empty answer can advance to a larger cap while
one remains. A deferred judgment reuses that answer on resume.

`POST /aggregate_metrics` recomputes scores from saved outcomes without model
calls. Missing and unscored cases remain separate from failures. The server
reports full accuracy only when all 571 cases have grades.

The verifier fixtures use fictional messages, streams and a deterministic
stand-in for the judge. They require neither registry access nor model keys.
