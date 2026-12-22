# Non-Agentic IF environment server

Use [the benchmark run instructions](../../benchmarks/non_agentic_if/README.md)
to generate and grade answers. The rollout driver owns both steps, so this
server rejects direct `POST /run` requests with HTTP 409.

`POST /aggregate_metrics` recomputes scores from saved outcomes without model
calls. Missing and unscored cases remain separate from failures. The server
reports full accuracy only when all 571 cases have grades.
