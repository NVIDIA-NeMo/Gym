# WebArena-Verified

This benchmark runs browser tasks against seeded web applications and grades terminal submissions with ServiceNow's offline WebArena-Verified evaluator. Gym provides task preparation, episode scheduling, model routing and score collection. Running episodes also requires a separately supplied BrowserGym runner that implements the interface below. Installing BrowserGym alone does not install those runner entrypoints.

| Tasks from WebArena-Verified 1.2.3 | Count |
| --- | ---: |
| Magento `shopping_admin` mutation tasks | 78 |
| GitLab, all task types | 180 |
| Reddit, all task types | 106 |
| **Single-site tasks with one start URL** | **364** |

Preparation checks the SHA-256 of the official catalog and emits only the task ID and site. At runtime the official `agent-input-get` command renders the task for the deployed site. Reference answers and evaluator rules stay with the grader. The existing `webarena` benchmark uses a different task population, observation and action space, and evaluation protocol. Report scores for the two benchmarks separately.

## Prepare and validate

From a Gym checkout:

```sh
gym eval prepare --benchmark webarena_verified
gym env validate webarena_verified
```

## Runner interface

Set `WAV_HARNESS_ROOT` to a clean local checkout of the compatible runner and `WAV_HARNESS_REVISION` to the full commit ID selected for the evaluation. Gym checks both before admitting work. Record the revision and actor settings with results. The public Gym package provides the adapter; obtain the runner and its browser runtime independently.

The adapter executes `eval/run_webarena_magento.py`, `eval/run_webarena_gitlab.py`, or `eval/run_webarena_reddit.py` with the browser interpreter and the checkout's `src` and `eval` directories on its Python path. The command for one attempt is:

```sh
"$WAV_BROWSER_PYTHON" "$runner" "$input_json" "$attempt_dir" \
  --config "$WAV_SITE_CONFIG" --actor "$WAV_ACTOR_DIR/$site.json" \
  --endpoint "$gym_rollout_model_url" --whole-page --full-forms --setup-v3
```

The input contains one official task. Before the first observation the runner restores the site's seeded database. For GitLab, restore the matching Gitaly repository snapshot together with PostgreSQL. Verify a known seeded project's HEAD before taking the snapshot and after a reset. Synthetic-world initialization can erase the benchmark repositories. Give each Gym environment server exclusive access to its site stack.

The model receives the current whole-page text accessibility tree, form choices, and a rolling history of four observation/action pairs. The runner accepts one literal browser action per turn: `click`, `fill`, `select_option`, `goto`, `go_back`, `scroll`, or `send_msg_to_user`. A terminal message carries a structured response. The runner owns the browser session, login, reset, transcript and capture. It writes the following into `$attempt_dir/<official-task-id>/`:

| Artifact | Purpose |
| --- | --- |
| `episode.json` | Includes `stop_reason`. Completed submissions use `terminated`. Policy stops include `invalid_action`, `time_limit`, `step_limit` and `truncated`. |
| `network.har` | Captured browser traffic with nonempty HAR entries. The grader reads this evidence for network-event checks. |
| `agent_response.json` | The structured submission, present when the runner terminates with an answer. |
| `eval_result.json` | Written by ServiceNow's `eval-tasks` after a terminal submission. |

## Run the three-site sample

Install the official grader into a separate Python environment:

```sh
uv venv --python 3.12 /opt/webarena/grader
uv pip install --python /opt/webarena/grader/bin/python webarena-verified==1.2.3
```

Supply these settings to the Gym environment-server process. Use absolute paths for files and executables.

| Variable | Setting |
| --- | --- |
| `WAV_HARNESS_ROOT`, `WAV_HARNESS_REVISION` | Runner checkout and the expected full Git commit ID |
| `WAV_BROWSER_PYTHON` | Interpreter with the runner's BrowserGym, Playwright and Chromium runtime configured |
| `WAV_GRADER` | Path to the pinned `webarena-verified` executable |
| `WAV_SITE_CONFIG` | ServiceNow site configuration with a reachable HTTP URL, active index and login for each site |
| `WAV_ACTOR_DIR` | Directory with the runner's `shopping_admin.json`, `gitlab.json` and `reddit.json` actor configs for the served policy |
| `WAV_EVIDENCE_DIR` | Persistent directory for private attempt evidence. HARs and browser logs may contain credentials. |

Use the grader's default catalog and filenames. Configure actor files with the served model ID and allowed response aliases, weights revision, prompts, temperature, output-token limit and step budget. An example evaluation budget is temperature 0, 1,024 output tokens and 40 actions with a 900-second browser interaction limit. The adapter admits one episode at a time with a default 2,700-second deadline including setup and grading. It allocates a separate evidence directory for every physical attempt.

```sh
gym eval run --benchmark webarena_verified --model-type vllm_model \
  --model "$POLICY_MODEL" --model-url "$POLICY_BASE_URL" --model-api-key "$POLICY_API_KEY" \
  --split benchmark --task-ids 423,44,27 --concurrency 1 --num-repeats 1 \
  --output results/webarena_verified/rollouts.jsonl
```

Omit `--task-ids` for the full prepared population. Gym's `simple_agent` instance supplies the dataset binding. The environment server owns the typed episode, while the browser runner sends chat completions to the rollout-qualified Gym model URL. Sampling and capture selection follow the episode request. The detailed trajectory remains in the runner artifacts. Gym trajectory export, agent-session continuation and training conformance are unverified.

The headline metric is mean binary reward over scored attempts. Report the scored denominator and infrastructure failures alongside it. A terminal submission receives the official grade after the adapter checks the task ID, site, catalog checksum, grader version and score. A valid policy stop without a submission scores zero. A reset failure, browser or model exception, missing evidence or inconclusive grade produces an episode failure without a reward. The adapter has no established seeded-site model baseline.

The Gym integration, official grader and pinned catalog use Apache-2.0. Operators supply the browser runner under its own license. [ServiceNow WebArena-Verified source and deployment documentation](https://github.com/ServiceNow/WebArena-Verified/tree/6473f72db5dcefc97b5725b59e734504edc28a21)
