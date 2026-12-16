# CoworkerBench on the Harbor task shape

The 100 [CoworkerBench](https://huggingface.co/datasets/mercor/coworker-bench) tasks (Apache-2.0) at revision
`53d88d526f1fb35e160383435c4442c9ef1132e7` (snapshot v1.0.0), run by the generic
[`harbor` environment server](../../../environment_servers/harbor/README.md). In each task the agent is one employee
of a simulated company, with simulated coworkers who have their own goals, deadlines and files, and a task is solved
only by working with them. The entry is `type = "benchmark"`: an evaluation dataset, not a training split.

```sh
python -m benchmarks.coworker_bench.prepare_harbor_env      # writes the 100 task folders into this folder
CB_WORLD_GOLD=1 gym dataset validate coworker_bench --sandbox opensandbox \
  --config environments/harbor/coworker_bench/harbor_opensandbox.yaml   # runs each solution/ through its verifier
gym eval run coworker_bench --agent <harness> --sandbox opensandbox \
  --config environments/harbor/coworker_bench/harbor_opensandbox.yaml \
  --output results/harbor/coworker_bench/<harness>/rollouts.jsonl \
  --model-type openai_model --model <model> --model-url <url>
```

The upstream tasks are already Harbor task folders (schema 1.3), so the prepare script copies them unchanged from the
pinned Hugging Face revision (about 4,900 files, so set `HF_TOKEN` if anonymous downloads are rate limited).
`dataset.toml` declares no source, the task folders and `manifest.toml` are gitignored beside this README, and both
commands resolve the entry name to this folder.

## Task shape

| Part | What it is |
| --- | --- |
| `instruction.md` | The agent's whole opening prompt. |
| `environment/docker-compose.yaml` | Two services. `main` is the agent's sandbox, an image pulled at a pinned digest (`environment/Dockerfile`). `world` runs the company: its apps, its coworkers and their model calls. It is built from `environment/world.Dockerfile`, which copies the task's `environment/world/` over a public base image. |
| `[[environment.mcp_servers]]` | `world` at `http://world:8080/mcp/` (streamable HTTP), the agent's only way to act in the company. The server grants it to the harness as a required tool, so the harness must take required MCP tool grants. |
| `[[verifier.collect]]` | After the agent's turn, asks the world to finish in-flight coworker work and write its final snapshot to `/logs/world/final_snapshot.tar.gz` (up to 1125 s). |
| `tests/` | A separate verifier, built from `tests/Dockerfile`, grades the snapshot against the task's checks (`tests/checks.json`) with an LLM judge and writes `reward.json`. |
| `solution/` | A scripted agent run that solves the task, used by `gym dataset validate`. With `CB_WORLD_GOLD=1` in the server's environment the coworkers are scripted too, so set it for validation only and leave it unset for model runs. The verifier still calls the judge model. |

Upstream reports pass@1 over three runs of every task, so `[gym.defaults]` sets `num_repeats = 3`. The task budgets
come from `task.toml`: 7500 s for the agent, 1125 s for the snapshot and 16200 s for the verifier.
[`harbor_opensandbox.yaml`](harbor_opensandbox.yaml) raises the episode deadline to 33,000 s to cover them.

## Models for the coworkers and the judge

The coworkers (in the `world` service) and the judge (in the verifier) call their models through LiteLLM. The task
files read these variables from the environment of the `gym dataset validate` or `gym eval run` command:

| Variable | Used by | Default |
| --- | --- | --- |
| `CB_VCA_MODEL` | coworkers | the packaged model, `fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash` |
| `CB_JUDGE_MODEL` | judge | the same packaged model |
| `CB_VCA_REASONING_EFFORT`, `CB_JUDGE_REASONING_EFFORT` | coworkers, judge | `none`, `high` |
| `CB_JUDGE_TIMEOUT_SEC` | judge | `3600` per judge session |
| provider keys and base URLs (`FIREWORKS_AI_API_KEY`, `OPENAI_BASE_URL`, `LITELLM_PROXY_API_BASE`, ...) | both | unset |

For an OpenAI-compatible endpoint of your own, name the model with LiteLLM's proxy prefix:

```sh
export CB_VCA_MODEL=litellm_proxy/<served-model> CB_JUDGE_MODEL=litellm_proxy/<served-model>
export LITELLM_PROXY_API_BASE=<url>/v1 LITELLM_PROXY_API_KEY=<key>
```

The endpoint must be reachable from the sandboxes. The tasks declare every LiteLLM provider variable, so a key the
server's environment holds for anything else reaches the world and verifier sandboxes too. Run the benchmark from an
environment that exports only the variables above.

## Requirements

- **OpenSandbox.** Compose tasks run only there, with networking and shared storage on
  ([`harbor_opensandbox.yaml`](harbor_opensandbox.yaml), which reads the storage root from
  `OPENSANDBOX_SHARED_STORAGE_PATH`).
- **A build registry.** `gym dataset validate` and `gym eval run` build every task's `world` and verifier images
  before the first rollout, so they need buildah, podman or docker and a repository to push to (`builds.repository`
  or `NEMO_GYM_BUILD_REPOSITORY`) that the sandboxes can pull from.
  See [Harbor image builds](../../../fern/versions/latest/pages/reference/configuration.mdx).
- **A harness that takes required MCP tool grants**, since the `world` tool server is the only way to do the work.

## Known limits

- A grading fault (the judge cannot be reached, the grader crashes, or the grade comes back void) leaves no reward,
  and the server measures such a rollout as 0 with `failure_kind` `harbor:missing_reward`, as Harbor does. Count those
  rows and rerun them before reading a score.
- Scores depend on the coworker and judge models as well as the agent's, so report them with all three.
