# CoworkerBench

[CoworkerBench](https://huggingface.co/datasets/mercor/coworker-bench) puts the agent in a simulated company as one
employee, with simulated coworkers who have their own goals, deadlines and files. Each of its 100 tasks is solved only
by working with them through the company's apps, which the agent reaches through one MCP tool server. An LLM judge
grades the company's final state against the task's checks, and the score is pass@1 over three runs of every task.

Source: the Hugging Face dataset `mercor/coworker-bench` at revision `53d88d526f1fb35e160383435c4442c9ef1132e7`
(snapshot v1.0.0), Apache-2.0. The tasks are already Harbor task folders, run unchanged by the
[`harbor` environment server](../../../environment_servers/harbor/README.md).

## Requirements

- OpenSandbox with networking and shared storage on. [`harbor_opensandbox.yaml`](harbor_opensandbox.yaml) reads the
  storage root from `OPENSANDBOX_SHARED_STORAGE_PATH`.
- buildah, podman or docker, and a repository the sandboxes can pull from (`builds.repository` or
  `NEMO_GYM_BUILD_REPOSITORY`). Every task's images are built before the first rollout. See
  [Harbor image builds](../../../fern/versions/latest/pages/reference/configuration.mdx).
- A harness that takes required MCP tool grants.

## Run it

```sh
python -m benchmarks.coworker_bench.prepare_harbor_env   # writes the 100 task folders here (HF_TOKEN if rate limited)
export CB_VCA_MODEL=litellm_proxy/<served-model> CB_JUDGE_MODEL=litellm_proxy/<served-model>
export LITELLM_PROXY_API_BASE=<url>/v1 LITELLM_PROXY_API_KEY=<key>
gym eval run coworker_bench --agent <harness> --sandbox opensandbox \
  --config environments/harbor/coworker_bench/harbor_opensandbox.yaml \
  --output results/harbor/coworker_bench/<harness>/rollouts.jsonl \
  --model-type openai_model --model <model> --model-url <url>
```

`CB_VCA_MODEL` sets the coworkers' model and `CB_JUDGE_MODEL` the judge's. Both default to the packaged
`fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash`, and the endpoint must be reachable from the sandboxes.
Every provider key in the command's environment reaches the sandboxes, so export only the variables above. Report a
score with the agent, coworker and judge models. A rollout the judge could not grade scores 0 with `failure_kind`
`harbor:missing_reward`, so count and rerun those rows before reading a score.
