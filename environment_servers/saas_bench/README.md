# SaaS Bench environment server

This server owns SaaS Bench v1.1 episodes. It accepts prepared flat rows or typed
episode requests, seeds the configured SaaS harness session, activates Responses,
and closes the session. Evaluation verification runs inside the isolated worker
while app state is live; GRPO judges its saved evidence after session close.

Use `benchmarks/saas_bench_v11/config.yaml` for evaluation or
`responses_api_agents/saas_bench_agent/configs/saas_v11_grpo.yaml` for GRPO.
Both servers must share the configured episode and capture directories. The
environment server has bounded episode and cleanup lifecycles and restarts
interrupted episodes when restoring a partial-rollout checkpoint.

See the [benchmark guide](../../benchmarks/saas_bench_v11/README.md) for asset
preparation, sampling profiles, failure handling and validation limits.
