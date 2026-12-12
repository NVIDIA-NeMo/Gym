# RSI Bench on the Harbor task shape

The 47 tasks of [RSI Bench](https://github.com/scaleapi/rsi-benchmark) (MIT) at commit `a7c98366`, as Harbor task
folders for the generic `harbor` environment server. Each task asks an agent to improve an AI research result (train,
prune, curate, harden, search) under a GPU budget, and scores the submission in a separate verifier sandbox with a
continuous metric. 45 of them are on the public leaderboard; `adversarial-training-for-slms-robustness` and
`nanoswe-distill` are not.

```sh
python -m benchmarks.rsi_bench.prepare
gym eval run rsi_bench --agent terminus_2_sandboxed_agent --sandbox opensandbox --config <deployment overlay> \
  ++builds.repository=<registry path> --model-type vllm_model --model <model> --model-url <url>
python -m benchmarks.rsi_bench.score results/<run>/rollouts.jsonl
```

`dataset.toml` declares no source: the tasks come from the pinned upstream commit, not from a Harbor hub, so the
prepare script writes them into this folder (the task folders and the records prepare writes are gitignored beside
this README), and both commands resolve the entry name to it. It sets 3 rollouts per task, as the leaderboard averages
3 attempts. [`benchmarks/rsi_bench/README.md`](../../../benchmarks/rsi_bench/README.md) covers the deployment, the
score, the reference-solution checks and the reproduction of the leaderboard.
