# VS-Bench reference agent

This agent forwards the pinned VS-Bench reasoning and perception agent's
model calls through a Gym model server. It preserves the source prompt and
retry behavior. See the [benchmark README](../../benchmarks/vs_bench/README.md)
for setup, source and dataset identity, and coverage requirements.
## HTTP retry regression

GitHub CI runs the reasoning bridge fixture through Gym's Docker provider.
It builds a test image from the pinned author source and hashed dependencies
and uses one synthetic Kuhn Poker row. The local policy endpoint returns HTTP
503 on the first call, and the test checks both successful recovery and retry
exhaustion. The fixture needs Docker but does not download the benchmark dataset
or use an external model endpoint.

To run the same fixture locally:

```bash
VS_BENCH_BUILD_TEST_IMAGE=1 gym env test +entrypoint=responses_api_agents/vs_bench_reference
```
