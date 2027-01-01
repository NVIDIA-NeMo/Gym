# Agent Money Bench Evaluation API

The **AMB Eval API** runs the 70 transaction tasks outside the [public ten](../README.md). It simulates purchases and grades each session against a separate ledger. The Gym benchmark identifier is `agent_money_bench/hosted`. These tasks have been used during development.

## Evaluation settings

The `heldout_70` split prepares the 70 references in the first AMB API task set in fixed order. The server supplies the user message when Gym opens a session. The same four tools and system message as the public selection apply. The default uses `simple_agent`, one repeat and up to 160 model turns. The service enforces the task's tool limit and expires a session one hour after initialization. The client uses a 30-second HTTP timeout and retries transport failures once with the same step. An expired session cannot be graded from model text. Start a fresh session and report its coverage separately.

## Request access

The [public ten](../README.md) run without an AMB account or key. To request access to the other 70 tasks, email [research@blockrun.ai](mailto:research@blockrun.ai?subject=AMB%20Eval%20API%20access%20for%20NeMo%20Gym) with the subject **AMB Eval API access for NeMo Gym**. A brief description of your team and intended evaluation is helpful. Leave credentials and private task data out of the request.

BlockRun reviews requests individually. If approved, obtain the service URL, shared protocol file and evaluation credential from BlockRun through a private channel. A model provider key cannot authenticate to this API.

## Configure Gym

On the machine running the resources server, keep the JSON profile outside your checkout. Use the supplied HTTPS origin for `server_url` and the AMB evaluation credential for `api_key`. An optional `ca_file` points to a trusted CA bundle. Set `AMB_HOSTED_PROFILE` to the absolute profile path, as shown below. Never pass the evaluation credential as `--model-api-key`.

Set `AMB_HOSTED_PROTOCOL` to the supplied protocol file for independent preparation. If you have the [public data](../README.md#run-the-public-benchmark) under its applicable terms, preparation can alternatively read the shared instruction and tool definitions from that archive. The public data license continues to apply to material copied from it.

Preparing the split writes 70 opaque references with the shared system message and tool schema. It fetches no private questions. At runtime, the service sends the selected user prompt to Gym. The runner and model see that prompt and the tool observations. The service receives the requested actions and report. Restrict access to the runner, logs, traces and rollout files. Do not publish these files or send prompts to an unapproved model provider.

## Run from the Gym root

The following checks work offline with installed dependencies. The fixtures test the client protocol. Only a live run exercises the internal grader.

```bash
export AMB_HOSTED_PROTOCOL="$HOME/.config/amb/hosted-protocol.json"
gym eval prepare --benchmark agent_money_bench/hosted
gym env validate agent_money_bench/hosted
gym env test agent_money_bench/hosted
gym env test --resources-server agent_money_bench_hosted +should_validate_data=true
```

For a three-task check, save the profile at the path below or adjust it to the location you use. Set `MODEL` and `MODEL_URL` for a trusted local Responses API model that accepts a placeholder model key.

```bash
umask 077
export AMB_HOSTED_PROFILE="$HOME/.config/amb/hosted.json"
chmod 600 "$AMB_HOSTED_PROFILE"
gym eval run --benchmark agent_money_bench/hosted --model-type openai_model \
  --model "$MODEL" --model-url "$MODEL_URL" --model-api-key offline-placeholder \
  --split benchmark --num-repeats 1 --limit 3 --output results/amb-hosted/rollouts.jsonl
```

Use `--limit 70` with a fresh output path for the full selection. Check coverage before comparing scores. Each valid session returns a binary `strict_pass` as `reward` and three indicators for answer correctness, evidence and report consistency. The primary metric is `mean/reward`. Report total simulated loss in USDC by dividing the sum of `loss_atomic` by 1,000,000. Report masked and failed sessions separately. Direct regrading from saved model text is unsupported.

The [Apache-2.0 license](../../../LICENSE) covers the client code and synthetic fixtures. AMB Eval API access is restricted and subject to service availability. The service, private cases and internal grader remain proprietary. Access to the public client grants no permission to redistribute task content. See the [client protocol](../../../resources_servers/agent_money_bench_hosted/README.md) for retries and failure handling.
