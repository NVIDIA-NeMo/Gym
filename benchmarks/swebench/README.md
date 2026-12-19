# SWE Bench

Adds multiple SWE benchmarks to Gym. These are useable across agents/harnesses.

## Details

- Data source: `princeton-nlp/SWE-bench_Verified`
- SWE Bench Multimodal (`benchmarks/swebench/multimodal/opencode.yaml`): the dev split of
  `SWE-bench/SWE-bench_Multimodal`, 100 JavaScript tasks. The prepare script downloads each
  issue's images and attaches them to the prompt, and stores the test patch's reference images
  for the verifier, so it needs internet access. Verification does not. See
  [SWE Bench Multimodal grading](../../resources_servers/swebench/README.md#swe-bench-multimodal-grading).
  `multimodal/hermes.yaml` runs the same tasks with Hermes, and `multimodal/pi.yaml` with Pi. As the recipes are,
  OpenCode and Pi download their runtimes into the task sandbox when a session starts. Their rollouts need internet
  access there (see [OpenCode](../../responses_api_agents/opencode_agent/README.md#environmentserver-sessions)
  and [Pi](../../responses_api_agents/pi_agent/README.md#runtime-and-model-requirements)).
- SWE Bench Multimodal test (`benchmarks/swebench/multimodal_test/opencode.yaml`): the test split of
  `SWE-bench/SWE-bench_Multimodal` at a pinned revision, 480 JavaScript and TypeScript tasks from eleven
  repositories, prepared like the dev split. The pinned SWE-bench harness (swebench 4.1.0) has no environment specs
  for these repositories, so the Resources Server evaluates each row with the image, evaluation script, log parser
  and evaluation type the row carries (`evaluation_spec_source: row`, SWE-bench's row format since swebench 5.0;
  see [Rows that define their evaluation](../../resources_servers/swebench/README.md#rows-that-define-their-evaluation)).
  `multimodal_test/hermes.yaml` runs the same tasks with Hermes. Run the dev and test recipes separately: each
  recipe's `--split benchmark` covers its own split.
  For 50 OpenLayers tasks, FAIL_TO_PASS lists only rendering cases (`./cases/<name>/main.js`), none of them a case
  the test patch adds, and the unpatched code passes them too: with no patch, 42 of the 47 such tasks graded were
  resolved. The recipes keep the dataset as published, so `mean/resolved` is the score on all 480 tasks.
  `mean/resolved_without_openlayers_rendering_only` is the score on the other 430; report which one you quote.

## Harnesses

Use the `opencode.yaml` recipe of Verified, Multilingual, Pro or Multimodal. It runs `opencode_agent` through
`single_agent_turn`, as `verified/hermes.yaml` and `multimodal/hermes.yaml` run Hermes and `multimodal/pi.yaml` runs
Pi: the Resources Server starts the task sandbox, lends it to the agent session, and grades the captured patch after
the agent closes. Rows reach it through the recipe's taskset (`swebench/verified`, `swebench/multilingual`,
`swebench/pro`, `swebench/multimodal` or `swebench/multimodal_test`, its catalog name).
All three harnesses receive the Multimodal issue images as prompt images.

Pro also has `codex.yaml` and `claude_code.yaml` recipes. They run `codex_agent` and `claude_code_agent` through
`single_agent_turn` the same way, borrowing the Resources-owned task sandbox. Both agents refuse sampling and output
limits in the request: set them on the model server, or Claude Code's output cap with its `max_output_tokens`.

The `opencode_legacy_agent.yaml` recipes of Verified, Multilingual, Pro and Multimodal are deprecated. They run
`opencode_sandboxed_agent` through the `legacy_agent` relay, and that agent
[will be removed](../../fern/versions/latest/pages/agent-server/integrate-existing-agents.mdx) after the Environment
Server migration. They stay to reproduce existing results, such as the
[Nemotron 3.5 Super](../nemotron_3.5_super/README.md) recipes. The two OpenCode adapters use different defaults, so
treat their scores as separate measurements.

## Example usage

```bash
# Prepare benchmark data
gym eval prepare --config benchmarks/swebench/verified/opencode.yaml

# Start the servers, collect rollouts from the prepared benchmark split, and stop the servers
gym eval run --model-type vllm_model \
    --config benchmarks/swebench/verified/opencode.yaml \
    --split benchmark \
    --output results/swebench_verified/rollouts.jsonl
```

## SWE-bench Pro with Copilot

The public SWE-bench Pro pairing uses the `single_agent_turn` Environment Server
and a Resources-owned task sandbox. See the
[Copilot composition instructions](../../responses_api_agents/copilot_agent/README.md#configure-and-run)
and [SWE-bench Pro data preparation](../../resources_servers/swebench_pro/README.md).

| Harness | Config import | Agent Server | Resources tool grants |
| --- | --- | --- | --- |
| [Copilot](../../responses_api_agents/copilot_agent/README.md) | `responses_api_agents/copilot_agent/configs/copilot_agent.yaml` | `copilot_agent` | `[]` |

The Resources config declares Copilot in `allowed_agents`. Supply a reachable
Gym Model Server and sandbox provider, then use the `swebench_pro` taskset and
`swebench_pro_resources_server` binding. This is an evaluation pairing; token-ID
capture for training is not supported.
