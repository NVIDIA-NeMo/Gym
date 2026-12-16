# RSI Bench on the Harbor task shape

The 47 tasks of [RSI Bench](https://github.com/scaleapi/rsi-benchmark) (MIT) at commit `a7c98366`, as Harbor task
folders for the generic `harbor` environment server. Each task asks an agent to improve an AI research result under a
GPU budget and scores the submission in a separate verifier sandbox with a continuous metric. 45 are on the public
leaderboard.

```sh
python -m benchmarks.rsi_bench.prepare
gym eval run rsi_bench --agent terminus_2_sandboxed_agent --sandbox opensandbox --config <deployment overlay> \
  ++builds.repository=<registry path> --model-type vllm_model --model <model> --model-url <url>
python -m benchmarks.rsi_bench.score results/<run>/rollouts.jsonl
```

Prepare writes the tasks from the pinned upstream commit into this folder (gitignored). `dataset.toml` sets 3 rollouts
per task, as the leaderboard averages 3 attempts. See [`benchmarks/rsi_bench/README.md`](../../../benchmarks/rsi_bench/README.md)
for the deployment and the score.
