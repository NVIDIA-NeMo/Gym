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
