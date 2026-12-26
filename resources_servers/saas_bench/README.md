# SaaS Bench verifier

This stateless resources server receives the SaaS worker evidence carried on the
agent response. Evaluation projects the live-state verifier's measured reward;
GRPO runs the configured frozen-rubric judge against saved actor evidence. It
never reruns the actor, owns no live applications, and returns no trajectory.
The agent session close supplies the actor-only trajectory to Gym.

Use `benchmarks/saas_bench_v11/config.yaml` or the GRPO preset in
`responses_api_agents/saas_bench_agent/configs/saas_v11_grpo.yaml`. Both bind
Gym's existing `single_agent_turn_legacy` server. Failed judge calls stay masked
and are retried; only successful finite judgments are persisted for reuse.
Keep hosted judge credentials in the resources-server environment.

Offline CI runs the committed `tests/verifier_cases.jsonl` fixture through the real
reward projection for full, zero and malformed evidence. The benchmark manifest
names this resources server so `gym env test +entrypoint=resources_servers/saas_bench
+should_validate_data=true` selects the manifest fixture contract. These fixtures
do not replace the real-model evaluation and GRPO qualification.
