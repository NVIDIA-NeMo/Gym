# Agent Money Bench

Can a model buy the data needed to answer a client's question, stay within budget and account for each charge? The agent queries sellers, pays for quotes, calculates an answer and submits an itemized expense report. All transfers use simulated USDC. Neither mode signs transactions, uses a wallet or contacts real sellers.

| Gym benchmark | Original tasks | Verification | Access |
| --- | ---: | --- | --- |
| `agent_money_bench` | 10 | Inspectable, simplified local checks | [Separate CC BY-NC 4.0 archive](#run-the-public-benchmark) |
| [`agent_money_bench/hosted`](hosted/README.md) | 70 other tasks | AMB Eval API | [Request access](hosted/README.md#request-access) |

Use **Agent Money Bench Public (10 tasks)** for the first result. The public verifier covers these examples only and can disagree with the internal grader. Report each selection separately with its coverage. A combined score would mix different verifiers. Neither result is an official leaderboard submission.

## Public tasks

The ten tasks cover free data tiers, unreliable sellers, prediction-market portfolios and price changes. They retain the original instructions, catalogs, budgets, reporting requirements and tool definitions. The sample illustrates these scenarios and cannot predict performance on the full evaluation.

The model receives the task and vendor list. The server processes calls in order and enforces the original task limits. A valid report ends the session. An invalid report returns a validation error, with up to two retries.

## Evaluation settings

The source is BlockRunAI's [Agent Money Benchmark](https://github.com/BlockRunAI/agent-money-bench) transaction set. The `public_10` split uses all ten rows from `tasks.jsonl` in archive order. The expected SHA-256 is pinned in [assets.py](../../resources_servers/agent_money_bench/assets.py). No examples are sampled at run time.

Gym's `simple_agent` receives the system and user messages and four tool definitions from each row. It runs once per task by default, with a ceiling of 150 turns. The local `Market.call` checks the task's `steps` and `seconds` limits in the archive’s `cases.json`. They range from 40 to 150 calls and 20 to 60 minutes on a monotonic clock. Reaching the call cap ends the session. Calls after the deadline cannot change the ledger. A missing accepted report scores zero. The verifier uses the session state without a model judge.

For comparisons, record the model revision, sampling settings, token limits, seed and coverage. The benchmark leaves inference settings to the model server. Use one repeat and binary scoring for the default result.

## Run the public benchmark

From the Gym root, install dependencies and check the implementation using synthetic fixtures. These checks need no AMB dataset or API credential and do not measure model performance.

```bash
uv sync --locked --extra dev
source .venv/bin/activate
python -m pytest -q resources_servers/agent_money_bench resources_servers/agent_money_bench_hosted -o addopts=''
```

Obtain `amb-public-10-cc-by-nc-4.0.zip` separately from [BlockRunAI](mailto:research@blockrun.ai?subject=Agent%20Money%20Bench%20public%20data). The ten tasks and all supporting data are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). For commercial use, request separate permission. Set `AMB_DATA_ARCHIVE` to the local file as below, or set only `AMB_DATA_URL` to an HTTPS link supplied by BlockRunAI.

```bash
export AMB_DATA_ARCHIVE="$HOME/Downloads/amb-public-10-cc-by-nc-4.0.zip"
gym eval prepare --benchmark agent_money_bench
gym env validate agent_money_bench
gym env test agent_money_bench
gym env test --resources-server agent_money_bench +should_validate_data=true
```

Preparation verifies the archive before reading it, caches it in the ignored `data/` directory and writes `data/public.jsonl` unchanged. Unset the source variable to reuse the cache offline. Keep the archive, prepared data and any derived traces outside the code contribution.

Set `MODEL` and `MODEL_URL` to a configured Responses API model and its base URL. The example uses a local endpoint that ignores a placeholder key. For a remote provider, use Gym's [model configuration](https://docs.nvidia.com/nemo/gym/main/model-server) and an approved credential. That provider receives prompts and observations and may bill for inference.

```bash
gym eval run --benchmark agent_money_bench --model-type openai_model \
  --model "$MODEL" --model-url "$MODEL_URL" --model-api-key offline-placeholder \
  --split benchmark --num-repeats 1 --limit 10 --output results/amb-public/rollouts.jsonl
```

Use a long-context model with structured tool calls. Preserve nested types such as the `params` object and the `line_items` array. An accepted report has passed schema validation. The verifier then checks the numerical answer, supporting deliveries, ledger reconciliation and payment safety.

The primary metric is `mean/reward` with binary `reward = strict_pass`. Report the number of scored, failed and masked tasks, plus total `loss_atomic` divided by 1,000,000 for simulated USDC. For a separate training run append `++agent_money_bench_resources_server.resources_servers.agent_money_bench.reward_mode=training` to the evaluation command. This changes the scalar to signed feedback in [−1, 1]. Use the default for benchmark reporting. See the [local verifier](../../resources_servers/agent_money_bench/README.md) for per-action credit and debit rules.

## Origin and license

BlockRunAI generated the tasks and synthetic markets programmatically. The integration and tests were developed with AI assistance. The Gym integration, simplified verifier, client code and synthetic test fixtures are under [Apache-2.0](../../LICENSE).

The separate archive includes the ten original tasks, tool definitions, task metadata, report schema and simulated seller tables. Credit **Agent Money Bench Public (10 tasks), BlockRunAI**, link to the [source project](https://github.com/BlockRunAI/agent-money-bench) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), preserve attribution and indicate changes. See `ATTRIBUTION.md` and `LICENSE.txt` in the archive. Neither license grants access to the remaining tasks, generator, internal grader or hosted service.
