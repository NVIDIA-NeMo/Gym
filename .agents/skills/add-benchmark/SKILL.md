---
name: add-benchmark
description: >-
  Use when bringing an existing public or third-party benchmark into NeMo Gym and
  reproducing its published or reference score, including wrapping an upstream dataset,
  scorer or evaluation harness, and contributing that benchmark to Gym. Not for writing
  your own tasks or verifier, building a training environment, profiling rewards for RL
  training, adding a general-purpose agent harness, or running a benchmark that Gym already has.
---

# Add an existing benchmark to NeMo Gym

The benchmark already exists outside Gym: it has its own data, its own scorer and a score that someone published. The job is to bring it into Gym so that a Gym run reproduces that score, and to pass the checks a benchmark needs before it merges.

The Gym page [Add a benchmark](../../../fern/versions/latest/pages/contribute/environments/adding-a-benchmark.mdx) is the command reference. When it and this skill disagree, the page wins. This skill adds the order of work, the reproduction of the reference score, and the exit checks (Step 7).

## Use something else for these jobs

| Job | Where to go |
| --- | --- |
| Write your own tasks, or design a verifier with no upstream scorer to match | [Single Step Environment](../../../fern/versions/latest/pages/environment-tutorials/single-step-environment.mdx) and [Contribute environments](../../../fern/versions/latest/pages/contribute/environments/new-environment.mdx) |
| Build a training environment | [Contribute environments](../../../fern/versions/latest/pages/contribute/environments/new-environment.mdx): `gym env init --environment NAME` for one with its own resources server, `gym dataset init NAME` for task folders |
| Choose RL training tasks by their reward signal | the [`nemo-gym-reward-profiling`](../nemo-gym-reward-profiling/SKILL.md) skill |
| Add or update a general-purpose agent harness, one that many benchmarks can pair with | the [`add-harness`](../add-harness/SKILL.md) skill |
| Run, resume or recover an evaluation of a benchmark Gym already has | the [`run-and-babysit-eval`](../run-and-babysit-eval/SKILL.md) skill |
| Explain a score gap between two runs | the [`nemo-gym-analyzing-results`](../nemo-gym-analyzing-results/SKILL.md) skill |
| A crash, a stack trace, or servers that never start | the [`nemo-gym-debugging`](../nemo-gym-debugging/SKILL.md) skill |

## Step 0: Write down the reference before any code

Collect these from the upstream repository, paper or leaderboard. Ask the user for anything you cannot find. Never invent a revision, a licence, a maintainer or a score.

- **Source:** the repository or dataset, a pinned revision (commit, tag or dataset revision), the licences of the data and the code, the split and the task count.
- **Reference score:** the number, the headline metric in upstream units, where it comes from, and the conditions that produced it: model and provider, prompt, sampling (temperature, `top_p`, reasoning setting), token or step budgets, judge model, harness, repeats. The exit checks need it on a current frontier model (Step 7).
- **Tolerance:** how far a Gym run may differ, and why (the published spread, or the spread between repeats).

If no credible reference score exists, say so and do not make one up.

When the upstream code runs, run it yourself first, on the full split or a fixed sample, and keep its per-task outputs. Then a later gap is easy to place: the benchmark itself, or the Gym integration. If the published score is for an older model, run the upstream code on the full split with a current frontier model: that run becomes the reference score, and the published number stays in the README as historical.

## Step 1: Reuse and scaffold

A benchmark made of task folders (Harbor format: `task.toml`, `tests/`, `solution/`) has no resources server, manifest or `gym env` checks. Follow [Task-folder benchmarks](../../../fern/versions/latest/pages/contribute/environments/adding-a-benchmark.mdx#task-folder-benchmarks) instead of this step and Steps 2 to 5. Then reproduce the reference score (Step 6) with that page's `gym eval run <target> --agent <harness> --sandbox <provider>` command, and pass the exit checks (Step 7).

For any other benchmark, search before you build:

```bash
gym search "what the tasks test"
gym list resources-servers
gym env init --benchmark my_benchmark --profile custom-gym-verifier
```

- `gym env init` prints a deprecation notice. It is about new task-folder datasets, which `gym dataset init` scaffolds. A benchmark with its own resources server still uses `gym env init`.
- If an existing scorer exports `VERIFIER_FIXTURE` and computes the upstream metric, reuse it: `--reuse-verifier NAME` with its real reward contract, for example `--reward-range 0 1 --higher-is-better`.
- Pick `--profile` by who drives the episode ([Integration Profiles](../../../fern/versions/latest/pages/contribute/environments/new-environment.mdx#integration-profiles)). `custom-gym-verifier`: Gym's standard agent loop, and only the model's answers are scored. `external-agent-loop`: the upstream harness owns the episode and Gym adapts its result. `custom-gym-agent-loop` and `external-rollout-driver` are for agent behavior or rollout coordination that is itself part of what the benchmark measures.

### Pairing policy

Choose the task format and the episode owner before you wire the preset. Gym rows and Harbor task folders are both supported. Use agent sessions so harnesses stay interchangeable. Flat rows can use `single_agent_turn_legacy`; a taskset can use `single_agent_turn`. A benchmark that must run its upstream harness's entire episode through `/run` may use `legacy_agent` when its README documents why that single harness is required. This exception does not introduce new users of deprecated agents. See [Choose an environment server](../../../fern/versions/latest/pages/agent-interactions/index.mdx#choose-an-environment-server).

`gym env init` still wires `legacy_agent` around `simple_agent`. Unless the benchmark needs the exception above, switch flat rows to `single_agent_turn_legacy`, as `benchmarks/simpleqa/config.yaml` does.

For a coding harness in a task sandbox, pair the resources server with a session harness (`pi_agent`, `codex_agent`, `opencode_agent`, `openclaw_agent`, `hermes_agent`) through an environment server; see [Integrate existing agents](../../../fern/versions/latest/pages/agent-server/integrate-existing-agents.mdx). Do not wire a new benchmark to `opencode_sandboxed_agent`, `pi_sandboxed_agent`, `hermes_sandboxed_agent` or `miniswe_sandboxed_agent`, or to the `/run` path of `terminus_2_sandboxed_agent`: that path is deprecated, even though older presets still use it.

A benchmark that uses the `legacy_agent` exception still has its own manifest, as `benchmarks/pinchbench/` does. The rule against manifests in Step 4 covers `*_legacy_agent` run presets, such as `benchmarks/hle/opencode_legacy_agent.yaml`.

Never change the benchmark's data, prompt or scorer to fit a harness.

## Step 2: Prepare the data from the pinned source

- `benchmarks/my_benchmark/prepare.py` holds a synchronous `prepare()`. It downloads the pinned upstream revision, converts it to Gym rows, writes the dataset declared in `config.yaml` and returns its `Path`. Pass parameters through `prepare_script_args`, and declare extra preparation packages in `prepare_dependencies`.
- Keep the upstream task IDs and filtering.
- Store each reference answer in the field your verifier reads, never in model-visible input. The scaffold's verifier reads a top-level `expected_answer`. Add a test that sends one prepared row through `verify()`. It catches an answer the verifier cannot find, which would zero or mask every rollout.
- Reproduce the upstream prompt word for word. Use `prompt_source: template` with `prompt.yaml` for templated rows, `prepared` when the rows already hold `responses_create_params.input`, and `agent` when the harness builds the prompt.
- Commit only small representative examples that you have permission to publish. [benchmarks/.gitignore](../../../benchmarks/.gitignore) excludes JSONL files. To include a vetted example, run `git add --force -- benchmarks/my_benchmark/data/example.jsonl` for that file alone. A registry upload is not part of onboarding; see [Dataset sources](references/patterns.md#dataset-sources).

```bash
gym eval prepare --benchmark my_benchmark
```

Run preparation before validation: validation reads the prepared rows and does not download anything.

## Step 3: Port the scoring faithfully

Keep the upstream scoring contract and the aggregation used for the headline metric.

- Keep the upstream metric: its reward range, partial credit, answer extraction, normalization and known quirks. Do not round a partial-credit metric to pass or fail. Declare the real range in the manifest.
- Add regression cases taken from upstream examples: an input, the upstream score, and the Gym score, which must be equal.
- To score exactly as upstream does, call the upstream scorer as a pinned dependency (a package version, or a git URL pinned to a commit) when its licence is compatible with Apache-2.0: add it to the server's `pyproject.toml` and commit its `uv.lock`. Otherwise write an independent implementation, checked by the regression cases. Copy or adapt upstream code only when neither works, and then follow "Code provenance" in the root `AGENTS.md`: the source URL, revision and licence go in the file header and in the PR.
- Missing or malformed model output gets the score upstream gives it, usually 0. It must not crash the server.
- If scoring can hit an infrastructure failure (sandbox, provider, judge), that failure is not a wrong answer. Retry it a bounded number of times. When no grade is possible, report a typed ungraded failure, or return `mask_sample` with `failure_kind` (as `<server>:<kind>`) and `failure_reason`, and add a test for that path. A genuine wrong answer stays an unmasked zero.
- Make the server's async HTTP calls through `nemo_gym.client.http_client.request()` (aiohttp). If an upstream library imported into the server uses `httpx`, replace its transport with an adapter, as `resources_servers/tavily_search/app.py` does. An upstream harness that runs as its own process, as in `responses_api_agents/pinchbench/`, sends its model calls to Gym's model server instead; see [references/patterns.md](references/patterns.md#an-upstream-harness-that-owns-the-episode).

Read [references/patterns.md](references/patterns.md) for the repository examples to copy from: a judge, subprocesses, external tools, per-session state, and an upstream harness that owns the episode.

Before you write `verify()`, read [references/failure-handling.md](references/failure-handling.md). It says who must record the grade, which faults must be typed, and the fixtures that prove it.

## Step 4: Declare it: config, manifest and README

Edit `benchmarks/my_benchmark/config.yaml` and the component configs it includes. Define the resources server instance and the agent pairing.

Key points:
- `verified: false` is auto-added by pre-commit hook (set to `true` after baselining)
- `license` is required for `train` and `validation` datasets
- Agent references resources server and model server by instance name
- Every dataset of a config a manifest owns sets `taskset:`; `gym env init` writes it. Name it, and each `environment_server_routes` key, `<catalog name>` or `<catalog name>:<label>`: the benchmark dataset takes the catalog name, and a train, validation or example dataset adds its split (`my_benchmark:train`). The catalog name is the manifest's `name`, the folder path of its `manifest.yaml` under `benchmarks/` or `environments/`, such as `swebench/verified`; the optional label is run-local, such as a split (`:train`) or a harness route (`:opencode`). `tests/unit_tests/test_taskset_names.py` checks every config a manifest owns.
- Every config under `benchmarks/` or `environments/` that declares a dataset, a taskset route or a `harbor_target` is a manifest's config or a run preset of an entry that has one: each dataset's `taskset` and each route key names that entry, `<catalog name>` or `<catalog name>:<label>`. So a new benchmark or environment needs its `manifest.yaml` in the same PR, and a new run preset names the entry it runs. `tests/unit_tests/test_catalog_configs.py` checks this; do not add to its `UNCATALOGUED_CONFIGS` list, which only shrinks.

For a multi-turn benchmark, reuse the upstream harness or an existing agent; see [references/patterns.md](references/patterns.md#an-upstream-harness-that-owns-the-episode). Building a new agent is harness work: use the [`add-harness`](../add-harness/SKILL.md) skill.

For a manifest-backed workload, follow [Prepare data and complete the manifest](../../../fern/versions/latest/pages/contribute/environments/adding-a-benchmark.mdx#2-prepare-data-and-complete-the-manifest). Complete the metadata the author chooses: identity, description, authors, licensing, reward declaration and, for benchmarks, split and prompt source. Also complete the selection metadata: maintainers, capabilities, domains, overlaps, the benchmark's headline metric and run requirements. The [field reference](../../../fern/versions/latest/pages/contribute/environments/new-environment.mdx#field-reference) defines the allowed values.

Use the code, the data's licence and terms (for `licensing`), and information the user has supplied. Ask for missing maintainer identities instead of guessing. The literal `unknown` is supported by `capabilities`, `domains`, `requirements.gpu`, `requirements.network` and `primary_metric`; it is not a general value for every field. Take `capabilities` (`<capability>` or `<capability>/<specialization>`; the first entry is the main capability, and by convention its top level is the environment's coarse category, which readers and catalogs can group by) and `domains` (main domain first) from the lists in `nemo_gym/environment/capabilities_and_domains.yaml`; validation rejects other values. Write `capabilities: unknown` or `domains: unknown` when the value hasn't been established, never `unknown` inside a list, and an empty list when none applies. Choose them from what the tasks exercise and need, not from the benchmark's name. `domains` is separate from `domain`, Gym's single category, which stays as it is. Set `requirements.network` from what the code calls: `no-network`, `allowlist` for specific services such as a search API or a hosted judge model, or `public` for the open internet. List in `overlaps_with` the benchmarks that training on this environment would invalidate, for example because it uses the same source data; leave it absent unless an overlap is known. A harness pairing is a run preset, a config beside the entry's config, with no manifest of its own, as is any config that changes only what the benchmark leaves open. If the main config's Resources Server declares `allowed_agents`, add the preset's agent there only after a representative rollout shows that the pairing works, as the [Terminal Bench 2.1 note](../../../fern/versions/latest/pages/agent-server/integrate-existing-agents.mdx#swap-the-agent-or-the-benchmark) describes; until then, run the preset with `--allow-unsupported-pairing`. Whatever the benchmark's own config sets (its tasks, scoring method, tools, including no tools, and limits) is part of its taskset; whatever it leaves open, such as the harness's own system prompt, built-in tools and budget, goes with the harness. The judge model and the user simulator's model are run settings, recorded in the run's provenance file, not part of the taskset. Add a manifest only when the config changes something the benchmark sets, even when only its harness differs, nest it under the benchmark's, and name it after what it measures, not the harness: HLE's OpenCode and Pi presets add a code sandbox to a benchmark that gives the model no tools, so they run `hle/code_execution`. Do not add manifests for `*_legacy_agent` configs.

Replace every scaffold `TODO`. The `check-manifest-selection-fields` pre-commit hook fails until a manifest declares these selection fields. When wiring or dataset declarations change, edit the runtime config first, then synchronize the manifest's copied fields and review the diff:

```bash
gym env validate --manifest <path> --sync
```

Synchronization does not complete authored metadata. Keep `experimental: true`: it changes only with the Gym developers' approval.

Write the measurement contract in the benchmark README: the provenance from Step 0, the task contract (inputs, prompt, tools, sandbox, what the verifier reads), the scoring and run conditions, the reference score with its tolerance, and every known difference from upstream.

For a newly scaffolded scorer, run `uv lock --project resources_servers/my_benchmark` before the first fixture test and commit the lockfile. For a reused scorer, use the same benchmark fixture check below. Run the component suite when the scorer changes, using its actual name in `gym env test --resources-server <actual-scorer>`.

```bash
gym env validate my_benchmark
gym env test my_benchmark
```

A benchmark whose manifest has `resources_server: null` cannot use the fixture-based `gym env test my_benchmark` or `gym env publish my_benchmark` yet: test its scoring directly, run representative rollouts, and say so in the PR.

## Step 5: Smoke run, then read every trajectory

[Configure a model endpoint](../../../fern/versions/latest/pages/model-server/index.mdx), then run a few tasks. Give each run its own folder: `gym eval run` writes `quality_summary.json` next to the output file.

```bash
gym eval run --benchmark my_benchmark --model-type openai_model \
    --split benchmark --limit 5 --num-repeats 1 \
    --output results/my_benchmark_smoke/rollouts.jsonl \
    ++observability_enabled=true ++model_call_capture_dir="$PWD/results/my_benchmark_smoke/capture"
```

The two `++` settings turn on model-call capture, which local runs leave off. Without capture, checks that need it can be `unobserved`. A recorded verifier fault can still make the rollout `unhealthy`.

Pick tasks that exercise the prompt, tool, state, parsing and scoring paths that matter; the first five rows are often not representative. Read each trajectory, not only the mean reward. Look for truncated answers, malformed tool calls, parser mistakes, unexpected masks, infrastructure errors, verifier errors and leaked reference answers. Check that every reward is inside the declared range. A low reward alone does not mean the smoke failed.

## Step 6: Reproduce the reference score

Run the whole declared split under the reference conditions from Step 0, with repeats. Set a repeat budget or a precision target for the estimated headline score before running. For example, choose a confidence interval width in the metric's units. Set `--temperature`, `--top-p` and `--max-output-tokens` to the reference's values. This example assumes temperature 0:

```bash
gym eval run --benchmark my_benchmark --model-type openai_model \
    --split benchmark --num-repeats 4 --temperature 0 \
    --output results/my_benchmark_full/rollouts.jsonl \
    ++observability_enabled=true ++model_call_capture_dir="$PWD/results/my_benchmark_full/capture"
```

- Find the benchmark's declared headline metric in `rollouts_aggregate_metrics.json` and compare it to the reference score and tolerance in upstream units. For speech benchmarks that declare corpus word error rate, use corpus WER. Gym reports it separately from mean reward. Diff the per-task scores against the upstream outputs from Step 0. `gym eval compare --baseline <rollouts> --candidates <rollouts>` compares two Gym runs, for example before and after a fix.
- Outside the tolerance, find the cause before you claim anything. Check the per-task differences, the prompt, the answer parser, the sampling settings and the judge.
- A gap you cannot close is written in the README with its cause and size, never hidden.
- Check fidelity on more than one model, as the contribution guide asks of a fixed benchmark: an instruct and a thinking model, and an open and a closed model where you can. A closed model scoring below an open one, or any model far below what comparable models publish, usually means a parser or chat-template bug.

Report the headline metric, each repeat and the uncertainty of the estimate as available. State the difference from the reference and whether it is inside the tolerance. Include the counts of completed, missing, masked, infrastructure-error, verifier-error and malformed-output rollouts, every setting that differs from the reference, and what you found in the trajectories.

## Step 7: Exit checks

A benchmark merges only when it passes these checks. Put the evidence in the PR.

| Check | What it asks | How to check |
|---|---|---|
| Health | Very few rollouts are unhealthy. | `gym eval run` writes `quality_summary.json` into the run folder. `gym eval health-check <run_dir>` reruns the checks. Read the counts and check coverage. `unobserved` means a check lacked evidence, while a finding such as a verifier fault can still make the rollout `unhealthy`. |
| Evidence | Harness work only, which includes an upstream harness wrapped as an agent server. What it must pass depends on the capability level that [add-harness](../add-harness/SKILL.md) assigns: from the Observability level up, every rollout passes the `gym-p0/v1` evidence gate; at the Evaluation level it fails by design, so record the result and the gaps. | `python scripts/inspect_harness_conformance.py --bundle <run_dir>/rollouts.jsonl --output <dir>`. Exit 0 pass, 1 evidence failure, 2 checker error. |
| Score | The score matches the reference score, inside the tolerance, on one current frontier model. If the published score is for an older model, the reference is your upstream run from Step 0. | Compare the declared headline metric in upstream units as in Step 6. |
| Config | The resolved Gym config is saved with the result. | `gym eval run` saves `<stem>_resolved_config.yaml` beside the rollouts (here `rollouts_resolved_config.yaml`); `gym eval submit` saves `resolved-config.yaml` in its run folder. |

Read the rollouts, not the exit code: an exit of 0, an empty failures file and a rising rollout count prove nothing. List every health check you ignore (`--health-check-ignore`) in the PR, with the reason.

To run the finished benchmark as a submitted evaluation on a cluster (submit, resume, recover, acceptance gates), follow the [run-and-babysit-eval](../run-and-babysit-eval/SKILL.md) skill.

## Step 8: Publish check and PR

```bash
gym env publish my_benchmark
pre-commit run --all-files
```

`gym env publish` reruns validation and the fixture, rejects unfinished metadata, and checks catalog discovery. It uploads nothing and pushes nothing, and it cannot run yet with `resources_server: null` (Step 4). Hooks may edit files on the first run. Review the diff, stage generated changes that belong to the contribution, including the root `README.md` catalog update when applicable, and run again. Drop unrelated hook edits.

Sign off every commit (`git commit -s`); the cryptographic `-S` signature is optional. Follow the root `AGENTS.md` for the PR title and body. CI does not start on its own for unverified commits or external contributors: a maintainer must comment `/ok to test <full-sha>`. Use the `nemo-gym-pr-checks-and-labels` skill for CI routing and labels.

Keep each piece of evidence where it lasts:

| Where | What |
| --- | --- |
| Benchmark README | The measurement contract, the canonical run command, the reference score and tolerance, full-run results, known variance and limitations. |
| PR description | Evidence from the final tested commit, in the template below. |
| Run artifacts | Rollouts, logs, resolved config and aggregate metrics. Keep them outside Git and link them. |

```markdown
### Validation evidence

- Tested commit:
- Upstream source, revision and licences:
- Reference score, its conditions and the tolerance:
- Preparation, validation, fixture and component tests (commands and results):
- Smoke command and trajectory findings:
- Reproduction command, model and provider, sampling, budgets, repeats:
- Result: headline metric in upstream units, each repeat, uncertainty, and difference from the
  reference. Include completed, missing, masked, infrastructure-error, verifier-error and
  malformed-output counts:
- Health: `quality_summary.json` counts and any ignored checks with reasons:
- Artifact link:
- Differences from upstream, limitations and checks not run:
```

Leave API keys, other secrets and private task contents out of the PR.

## Common mistakes

| Mistake | Instead |
| --- | --- |
| Scoring a partial-credit metric as pass or fail | Keep the upstream metric and declare its real range. |
| Claiming parity from a five-task smoke | Run the full split with repeats (Step 6). |
| Changing the prompt or parser until the score matches | Find the cause of the gap; document any gap that remains. |
| Scoring an infrastructure failure as 0 | Mask it with `failure_kind` and `failure_reason`. |
| Committing the full dataset | Download it in `prepare.py` from the pinned revision. |
| Reading exit code 0 as a healthy run | Read the counts in `quality_summary.json`. |
| Inventing a revision, a maintainer or a reference score | Ask the user, or write that it is unknown. |
