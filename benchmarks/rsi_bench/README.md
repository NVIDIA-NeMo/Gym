# RSI Bench

[RSI Bench](https://github.com/scaleapi/rsi-benchmark) (Scale AI, MIT) measures whether an agent can improve AI research
results on its own. It has 45 leaderboard tasks across architecture, systems, pre- and post-training, data, evals,
alignment and harness optimization. Each is a Harbor task folder with a GPU budget of up to 12 H100-hours, a continuous
metric, a baseline and a theoretical best. Gym runs them through the generic `harbor` environment server from the
[`rsi_bench`](../../environments/harbor/rsi_bench/README.md) entry.

## Run it

```sh
python -m benchmarks.rsi_bench.prepare            # tasks at the pinned commit, into environments/harbor/rsi_bench/
gym eval run rsi_bench --agent terminus_2_sandboxed_agent --sandbox opensandbox --config deployment.yaml \
  ++builds.tool=docker ++builds.repository=$REGISTRY/rsi-bench \
  ++harbor_environment_server.environment_servers.harbor.default_episode_timeout_seconds=64800 \
  --model-type vllm_model --model <model> --model-url <url> --concurrency 24
python -m benchmarks.rsi_bench.score <run>/rollouts.jsonl --gpu-type H100 --json scores.json
```

- **Images.** Prepare builds the task images once and pushes them under `builds.repository`.
- **Sandboxes.** The tasks need OpenSandbox for their network policies and separate verifier sandboxes. 40 tasks need 1
  or 2 H100s: set `harbor_environment_server.environment_servers.harbor.gpu_sandbox_provider` to a second sandbox block
  in `deployment.yaml`, which also holds the connection settings and registry credentials.
- **Episode deadline.** Most tasks run 8-12 hours plus up to 6 hours of verification, so raise the default 6 hour
  episode timeout as above.
- **Shared memory.** `biomedical-tinyclip-data-curation` needs more than the default 64 MB `/dev/shm`. Set it through
  `sandbox_metadata`, e.g. `harbor_environment_server.environment_servers.harbor.sandbox_metadata."nemo.nvidia.com/shm": "17179869184"`.
- **Harness.** The leaderboard's open-weight rows used Terminus 2 at maximum reasoning effort, with model calls from the host.

## Score

`score.py` applies RSI Bench's own rule: an attempt scores `100 * max(-1, (reward - baseline) / (best - baseline))`,
0 when the verifier marks it `invalid`. Infrastructure failures make the task N/A. A task's score is the mean of its
attempts, and the overall score is the mean over scored tasks.

A run reports these tasks N/A unless the deployment provides what they need:

- **Credentials:** an LLM API key for `coding-harness-evolution`, `counterfactual-model-understanding`, `improve-pdhg`,
  `kv-cache-pruning-sglang`, `legal-retrieval-augmented-reasoning`, `llm-hpo-harness`, `prompt-injection-post-training`
  and `synthetic-world-supervision`. A build-time login for `relearning-resistant-unlearning` and
  `streaming-speaker-diarization`.
- **VM runtime or namespaces** (pass `--vm-runtime` when available): `benchmark-hardening`,
  `rebuild-training-environments-from-agent-traces`, `anytime-valid-improvement-auditor`,
  `length-extrapolating-architecture` and `vision-encoder-objective`.
- **A100-80GB:** `wanda-llm-pruning` (scored only when `--gpu-type` matches).
- **Per-sandbox kernel or user namespace:** `compositional-self-improvement`, `fixed-state-recall-mixer`,
  `hybrid-sequence-architecture-search`, `nanoswe-speedrun` and `swe-team-trust`.
- **Fully pulled images** (large weights served at verify time): `token-budget-policy`, `oversight-protocol-design` and
  `speculative-decoder-discovery`.

`adversarial-training-for-slms-robustness` and `nanoswe-distill` are not on the leaderboard.
