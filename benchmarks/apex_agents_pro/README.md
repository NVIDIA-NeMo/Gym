# APEX-Agents Pro

[Mercor's public split](https://huggingface.co/datasets/mercor/apex-agents-pro/tree/bf0de4575ba21dd0e51eeac45e23d194b9fc9012)
has 100 Harbor tasks in 10 domains, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Gym's Harbor environment server runs the original instructions, MCP apps, artifact collection
and RewardKit 0.2.3 grader. The release contains no oracle solutions.

| Agent | Docker smoke | OpenSandbox evaluation |
| --- | --- | --- |
| [ReAct Toolbelt](../../responses_api_agents/react_toolbelt_agent/) | `apex_agents_pro/harbor_docker_react_toolbelt` | `apex_agents_pro/harbor_opensandbox_react_toolbelt` |
| OpenCode 1.19.6 | `apex_agents_pro/harbor_docker` | `apex_agents_pro/harbor_opensandbox` |
| Stirrup 0.1.12 | `apex_agents_pro/harbor_docker_stirrup` | `apex_agents_pro/harbor_opensandbox_stirrup` |

The catalog name `apex_agents_pro` selects ReAct Toolbelt with OpenSandbox.
`apex_agents_pro/single_container` selects its Docker smoke preset with shared app state.
**OpenCode and Stirrup are unvalidated on this revision.** Their presets have configuration
tests, but neither has a graded APEX-Agents Pro rollout at this head.

## Leaderboard harness and differences

Use **ReAct Toolbelt with OpenSandbox** for the published harness. Gym runs Mercor's pinned
[Archipelago agent](https://github.com/Mercor-Intelligence/archipelago/tree/888cfeef61d2b2244e9db2abd33d4241aa155c85/agents/runner/agents/react_toolbelt_agent)
with the verbatim leaderboard system prompt and ATIF exporter from its
[Harbor adapter](https://huggingface.co/datasets/mercor/apex-agents-pro/tree/bf0de4575ba21dd0e51eeac45e23d194b9fc9012/agents/react_toolbelt_harbor).
It starts with Toolbelt list, inspect, add and remove, `todo_write` and `final_answer`.
The agent dynamically loads up to 80 task tools over MCP. It has no built-in shell or file tools.
Archipelago handles ReSum compaction at 70% of the context window, todo checks and termination.
OpenCode and Stirrup use different tools and context management.

The ReAct presets use Mercor's published settings for `openrouter/nvidia/nemotron-3.5-super-vl`,
including `reasoning_effort=high`, as defaults for a vLLM-served policy model. They set the
262,144-token window explicitly to avoid LiteLLM's fallback for a local alias. Adjust these
settings to match your model and endpoint. Model choice, provider, prompt fitting and
infrastructure can all affect scores.

Gym forwards both policy and summary calls through its model server, authenticates each MCP grant
and fails before inference if a required server is missing. The environment server writes the
verifier's ATIF from the returned transcript, including the accepted answer as the last agent message.
The system prompt stays in session observations. ATIF formatting and metadata differ from Mercor's
standalone file. Use the same task split, judge, scoring rule and repeat count when comparing runs.

## Setup

Run from the repository root with uv 0.13.4+, Git LFS, Docker Compose v2 and BuildKit. Use an isolated builder
with PID namespaces. The apps seed script stops processes during the image build. Never run it on the host.
OpenCode setup needs GitHub and npm access on the driver and in the task sandbox. For Stirrup
and ReAct Toolbelt, the agent server builds and caches a Python runtime and uploads it at session
setup. See [prebuilding the Toolbelt runtime](../../responses_api_agents/react_toolbelt_agent/README.md#runtime)
for drivers without GitHub or PyPI access.

```bash
uv sync --frozen --extra dev --extra sandbox
export APEX_JUDGE_API_KEY="${OPENROUTER_API_KEY:?set the judge key}"
: "${POLICY_URL:?set the policy endpoint URL including /v1}"
```

Serve the policy model with vLLM using `--max-model-len 262144`, tool calling and reasoning parsing enabled.
The presets include Gym's vLLM model server. Set `POLICY_API_KEY` if required and use
`--model <served-name>` if the endpoint uses a name other than `policy-model`. The model server pins
temperature 1.0 and top-p 0.95. All presets default to four repeats, up to 131,072 output
tokens per call, 1,000 steps and 21,600 seconds per task. Preparation doubles Mercor's 10,800-second
agent limit once. Task-specific verifier limits are unchanged. The model server can reduce the
output budget to fit the prompt. Check the endpoint's tool limit for Stirrup and OpenCode, as
18 tasks expose eight or nine MCP servers. ReAct Toolbelt forwards image results to the model.
Use a vision-capable endpoint for those tools. For OpenCode, append `++policy_image_input=true`
to enable images.

Stirrup uses the task's filesystem, code execution and app tools over MCP. Its own shell and
image viewer are disabled. It exposes all discovered tools and writes the accepted `finish.reason`
as the final assistant text for the verifier's ATIF reader. It enables thinking, compacts at 70%
of the context window and recovers from truncation and context overflow. These history
rewrites are unsuitable for training token capture.

Preparation fetches revision `bf0de4575ba21dd0e51eeac45e23d194b9fc9012` once, checks the pinned
SHA-256 of `dataset.toml` and each published task digest, then writes `apex_agents_pro.jsonl`,
`source.json` and `apex_agents_pro/` under `benchmarks/apex_agents_pro/data/<backend>/`.
Pass `--source /path/to/hydrated/checkout` for offline preparation. Gym builds the images and
rematerializes the rows with the dataset digest on launch.

## Local Stirrup MCP check

This test runs the staged Stirrup runner with a scripted model server and two authenticated
MCP sessions. It checks tool discovery, the result sent back to the model, the final answer
in ATIF and session cleanup. It needs no policy or judge key. Use the Docker smoke below
to exercise a public task and its verifier.

```bash
agent=responses_api_agents/stirrup_agent
uv run --project "$agent" --frozen python -m pytest -q \
  "$agent/tests/test_sessions.py::test_mcp_tool_reaches_the_model_and_finish_reaches_harbor[borrowed]"
```

## Local Docker smoke

Gym's Docker provider runs one container per sandbox. This preset combines the agent workspace
and apps in one image and redirects app captures to that container. The agent can access app
state, so use it for smoke tests only. The verifier still runs separately.

```bash
unset NEMO_GYM_BUILD_REPOSITORY
uv run --no-sync python benchmarks/apex_agents_pro/prepare.py --backend docker
uv run --no-sync gym eval run --benchmark apex_agents_pro/harbor_docker_react_toolbelt --sandbox docker \
  --model-url "$POLICY_URL" --only-tasks task-02d66704dd184c7a9068c53616102f1c \
  --num-repeats 1 --concurrency 1 --output results/apex-pro-toolbelt-smoke/rollouts.jsonl
uv run --no-sync python benchmarks/apex_agents_pro/score.py results/apex-pro-toolbelt-smoke/rollouts.jsonl --tasks 1 --repeats 1

uv run --no-sync gym eval run --benchmark apex_agents_pro/harbor_docker_stirrup --sandbox docker \
  --model-url "$POLICY_URL" --only-tasks task-02d66704dd184c7a9068c53616102f1c \
  --num-repeats 1 --concurrency 1 --output results/apex-pro-stirrup-smoke/rollouts.jsonl
uv run --no-sync python benchmarks/apex_agents_pro/score.py results/apex-pro-stirrup-smoke/rollouts.jsonl --tasks 1 --repeats 1

uv run --no-sync gym eval run --benchmark apex_agents_pro/harbor_docker --sandbox docker \
  --model-url "$POLICY_URL" --only-tasks task-02d66704dd184c7a9068c53616102f1c \
  --num-repeats 1 --concurrency 1 --output results/apex-pro-smoke/rollouts.jsonl
uv run --no-sync python benchmarks/apex_agents_pro/score.py results/apex-pro-smoke/rollouts.jsonl --tasks 1 --repeats 1
```

## Remote OpenSandbox cluster

Use a driver with Docker BuildKit, registry write access and a reachable policy endpoint.
The OpenSandbox deployment needs direct pod-to-pod TCP, shared host storage
and a route back to Gym's model server. If the driver hostname does not resolve to a reachable
address, append `++default_host="$GYM_HOST_IP"` with that address. The agent reaches the apps
container's MCP ports through loopback forwarding. Both containers mount the workspace and readiness volumes.
Budget 4 CPUs and 24,000 MiB **each**. The separate verifier needs outbound judge access.
On IPv4-only workers, check that the OpenSandbox loopback relay tolerates unavailable IPv6.
For long tasks, check that the Compose volume helper outlives the services through cleanup.
A three-hour helper can expire before the six-hour policy budget ends and prevent grading.
The presets target Linux AMD64. The base manifests include ARM64, but task dependencies still
need an ARM64 build check. The policy server and sandbox workers may have different architectures.
Gym's Singularity path cannot run these Compose groups.

```bash
: "${OPENSANDBOX_DOMAIN:?}" "${OPENSANDBOX_API_KEY:?}"
: "${APEX_SHARED_STORAGE:?absolute shared host path}" "${NEMO_GYM_BUILD_REPOSITORY:?writable registry prefix}"
uv run --no-sync python benchmarks/apex_agents_pro/prepare.py --backend opensandbox
uv run --no-sync gym eval run --benchmark apex_agents_pro/harbor_opensandbox_react_toolbelt --sandbox opensandbox \
  --model-url "$POLICY_URL" --concurrency 4 --output results/apex-pro-toolbelt/rollouts.jsonl
uv run --no-sync python benchmarks/apex_agents_pro/score.py results/apex-pro-toolbelt/rollouts.jsonl

uv run --no-sync gym eval run --benchmark apex_agents_pro/harbor_opensandbox_stirrup --sandbox opensandbox \
  --model-url "$POLICY_URL" --concurrency 4 --output results/apex-pro-stirrup/rollouts.jsonl
uv run --no-sync python benchmarks/apex_agents_pro/score.py results/apex-pro-stirrup/rollouts.jsonl

uv run --no-sync gym eval run --benchmark apex_agents_pro/harbor_opensandbox --sandbox opensandbox \
  --model-url "$POLICY_URL" --concurrency 4 --output results/apex-pro/rollouts.jsonl
uv run --no-sync python benchmarks/apex_agents_pro/score.py results/apex-pro/rollouts.jsonl
```

## Judge and Rubric Score

The separate verifier defaults to `openrouter/deepseek/deepseek-v4.1-flash` with low reasoning effort.
The judge must support strict JSON schema responses and the configured reasoning effort.
For a compatible custom endpoint, set `APEX_JUDGE_API_KEY` to its own key and append
`++judge_model_name=openai/<model> ++judge_base_url=https://host/v1 ++judge_reasoning_effort=low`
to the run command. Only the verifier receives that key.

Gym takes each task's critical criteria from `tests/inputs/banding.json` under `core`.
The pinned release has 3,087 criteria across 100 tasks. Each task has one to three core
criteria, 220 in total, including 17 Python database checks. TOML severity labels do not
determine which criteria are critical.

The verifier records three scores under `verifier_rewards`.

- **`rubric_score`** is the fraction of binary criteria met, including automatic failures in
  the denominator. Missing any core criterion zeros the run. With all core criteria met,
  passing 20 of 23 earns 87.0%. This is Gym's `reward` and the metric aggregated by `score.py`.
- **`weighted_rubric_score`** sums the `banding.json` shares of passed criteria. The same
  core rule zeros this score.
- **`upstream_reward`** preserves Mercor's original weighted reward with its caps for core misses.

Mercor's database judge fails closed. A check that runs out of time or iterations, or cannot
corroborate an action, scores zero and stays in the denominator. An inconclusive core check
zeros the rollout. `db_inconclusive` counts these checks in `reward.json` and `verifier_rewards`.
They do not mask the rollout.

Missing or invalid banding data leaves the run ungraded. Preparation copies `score.py` into
each task's verifier image. After changing it, rerun preparation and refresh the verifier images.
Aggregating existing JSONL reads the recorded scores. Recomputing them requires the original
criterion verdicts and banding files.

`score.py` averages the four runs of each task, then the 100 task means. Its 95% percentile
interval resamples whole tasks with replacement (10,000 draws, seed 0). It excludes masked
attempts and rejects incomplete, duplicate or ungraded runs. A missing deliverable can earn a genuine zero.

### Recover after a judge outage

If grading fails without a complete set of verdicts, the verifier wrapper exits 75 without a
reward. Harbor masks that attempt as `harbor:verifier_unavailable`. After restoring the judge,
repeat the same command with `+resume_from_cache=true` to finish pending work. Gym does not
automatically regrade these saved masked rows.

Check `rollouts_coverage.json` and the masked task IDs in `rollouts.jsonl`. If any repeats
are still missing a grade, rerun the affected tasks with `--only-tasks task-id-1,task-id-2`,
the original repeat count and settings, and fresh `--output` and `+harbor_output_root` paths.
Keep the original files. In a separate scoring JSONL, retain the original graded rows and add
only replacements for missing `(_ng_task_id, _ng_rollout_index)` pairs. Run `score.py` with
the original `--tasks` and `--repeats` counts. Record how many attempts were masked and why.
